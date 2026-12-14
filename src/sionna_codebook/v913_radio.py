"""PADC-style learned finite-alphabet BPASDC with an uncoded Sionna link."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from sionna.phy.mapping import Constellation

from v912_radio import RadioResult, SionnaChannel, _sionna_device_name


SUPPORTED_ORDERS = (64, 128, 256)
CALIBRATION_RATES = (6, 12, 16, 20, 24, 32, 48)
CALIBRATION_SNRS = (10., 15., 20.)


def normalize_points(values):
    centered = values - values.mean(dim=0)
    return centered / centered.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()


def initialize_points(order):
    # The supplied PADC package starts from a matched Sionna 64-point model.
    # The distribution omits its weights, so initialize from official Gray QAM.
    points = torch.view_as_real(Constellation("qam", 6, precision="single", device="cpu")()).detach()
    generation = 0
    while len(points) < order:
        distance = torch.cdist(points, points)
        distance.fill_diagonal_(math.inf)
        radius = .22 * distance.amin(dim=1)
        angle = torch.arange(len(points), dtype=points.dtype) * 2.39996323 + .7 * generation
        offset = torch.stack((angle.cos(), angle.sin()), dim=-1) * radius[:, None]
        points = normalize_points(torch.stack((points - offset, points + offset), dim=1).flatten(0, 1))
        generation += 1
    return points.contiguous()


def squared_distance(pairs, points):
    return pairs.square().sum(-1, keepdim=True) + points.square().sum(-1) - 2 * F.linear(pairs, points)


class PADCCodebook(SionnaChannel):
    """One learned constellation symbol per active complex latent; soft bit receiver."""

    checkpoint_format = "BPASDC-SIONNA-v913-padc"

    def __init__(self, order, device, pilot_symbols, chunk_size=128):
        super().__init__(device, pilot_symbols)
        if order not in SUPPORTED_ORDERS or chunk_size < 1:
            raise ValueError("Q must be 64, 128 or 256 and chunk size must be positive")
        device = _sionna_device_name(device)
        self.order = order
        self.bits_per_symbol = order.bit_length() - 1
        self.chunk_size = chunk_size
        self.temperature = .45
        self.radio_config = dict(quantizer="learned_complex_codebook", quant_levels=order,
                                 bits_per_symbol=self.bits_per_symbol, pilot_symbols=pilot_symbols,
                                 chunk_size=chunk_size, calibration_rates=list(CALIBRATION_RATES),
                                 calibration_esn0_db=list(CALIBRATION_SNRS))
        self.codebook = nn.Parameter(initialize_points(order).to(device))
        shifts = torch.arange(self.bits_per_symbol - 1, -1, -1, device=device)
        labels = (torch.arange(order, device=device)[:, None] >> shifts[None, :]) & 1
        self.register_buffer("labels", labels.float(), persistent=False)
        self.register_buffer("log_scale_grid", torch.zeros(43, 3, device=device))
        self.receiver = nn.Sequential(
            nn.Linear(4, 64, device=device), nn.SiLU(),
            nn.Linear(64, 64, device=device), nn.SiLU(),
            nn.Linear(64, self.bits_per_symbol, device=device),
        )
        nn.init.zeros_(self.receiver[-1].weight)
        nn.init.zeros_(self.receiver[-1].bias)

    def set_temperature(self, progress):
        self.temperature = .45 * (.09 / .45) ** progress

    def _quantize(self, latent, points, *, soft_st):
        pairs = latent.float().flatten(1).reshape(len(latent), -1, 2)
        payload, indices = [], []
        for chunk in pairs.split(self.chunk_size, dim=1):
            distance = squared_distance(chunk, points)
            idx = distance.detach().argmin(dim=-1)
            hard = points[idx]
            if soft_st:
                soft = (-distance / self.temperature).softmax(dim=-1) @ points
                hard = hard + (soft - soft.detach())
            payload.append(hard)
            indices.append(idx)
        return self._as_complex(torch.cat(payload, dim=1)), torch.cat(indices, dim=1)

    def transmit_scale(self, c, snr):
        grid = self.log_scale_grid[c - 6]
        coord = ((snr - 10.) / 5.).clamp(0, 2)
        lo = coord.long().clamp(max=1)
        value = torch.lerp(grid[lo], grid[lo + 1], coord - lo)
        return value.exp().unsqueeze(-1)

    @torch.no_grad()
    def calibrate(self, core, model, cfg, training_images):
        """Set image-independent TX gain from the fixed training-only panel."""
        was_training = model.training
        model.eval()
        points = normalize_points(self.codebook)
        anchor_values = []
        try:
            for snr in CALIBRATION_SNRS:
                with core.v5_amp(cfg):
                    shared = model.features(training_images, snr)
                values = []
                for c in CALIBRATION_RATES:
                    with core.v5_amp(cfg):
                        latent = model.encode(shared, c, snr)
                    tx, _ = self._quantize(latent, points, soft_st=False)
                    values.append(-.5 * tx.abs().square().mean().clamp_min(1e-8).log())
                anchor_values.append(torch.stack(values))
        finally:
            model.train(was_training)
        grid = torch.stack(anchor_values, dim=-1)
        anchors = torch.tensor(CALIBRATION_RATES, device=grid.device)
        cs = torch.arange(6, 49, device=grid.device)
        hi = torch.searchsorted(anchors, cs, right=True).clamp(1, len(anchors) - 1)
        lo = hi - 1
        fraction = ((cs - anchors[lo]) / (anchors[hi] - anchors[lo])).unsqueeze(-1)
        self.log_scale_grid.copy_(torch.lerp(grid[lo], grid[hi], fraction))

    def _app_bit_llr(self, symbol_posterior):
        bit_one = (symbol_posterior @ self.labels).clamp(1e-6, 1. - 1e-6)
        return torch.logit(bit_one)

    def metrics(self, symbol_logits, tx_bits, tx_indices, *, loss=True):
        llr = self._app_bit_llr(symbol_logits.softmax(-1))
        bit_loss = F.binary_cross_entropy_with_logits(llr, tx_bits) if loss else None
        with torch.no_grad():
            ber = ((llr > 0) != tx_bits.bool()).float().mean(dim=(1, 2))
            ser = (symbol_logits.argmax(dim=-1) != tx_indices).float().mean(dim=1)
        return bit_loss, ber, ser

    def forward(self, z, snr_db, channel, noise=None, h=None, pilot_noise=None, *, neural=True, metrics=True):
        if z.ndim != 4 or z.shape[-2:] != (8, 8) or not 6 <= z.shape[1] <= 48:
            raise ValueError("Expected a BPASDC latent shaped [batch, c=6..48, 8, 8]")
        with torch.autocast(z.device.type, enabled=False):
            snr = torch.as_tensor(snr_db, dtype=torch.float32, device=z.device).reshape(-1).expand(len(z))
            n0 = torch.pow(10., -snr[:, None] / 10.)
            points = normalize_points(self.codebook)
            train_tx = self.training and torch.is_grad_enabled() and (self.codebook.requires_grad or z.requires_grad)
            tx, indices = self._quantize(z, points, soft_st=train_tx)
            scale = self.transmit_scale(z.shape[1], snr)
            tx = tx * scale
            y, pilots = self._observations(tx, n0, channel, noise, h, pilot_noise)
            h_hat = pilots.mean(dim=1, keepdim=True)
            power = h_hat.abs().square().clamp_min(1e-7)
            pilot_var = (pilots - h_hat).abs().square().sum(dim=1) / (self.pilot_symbols - 1)
            cqi = (10 * torch.log10(power[:, 0] / pilot_var.clamp_min(1e-8))).clamp(-40, 40)
            estimated_snr = (snr + 10 * power[:, 0].log10()).clamp(-15, 30)
            matched = y * h_hat.conj() / scale
            equalized = matched / power
            mmse = matched / (power + n0)
            effective_noise = (n0 * (1 + 1 / self.pilot_symbols) / (power * scale.square())).clamp_min(1e-7)
            recovered, scores, bit_llrs = [], [], []
            for a, b in zip(equalized.split(self.chunk_size, 1), mmse.split(self.chunk_size, 1)):
                app = -squared_distance(torch.view_as_real(a), points) / effective_noise[..., None]
                if neural:
                    features = torch.stack((b.real, b.imag, (-effective_noise.log10() / 3).expand_as(b.real),
                                            (power.log10() / 3).expand_as(b.real)), dim=-1)
                    llr = self._app_bit_llr(app.softmax(-1)) + 4 * torch.tanh(self.receiver(features))
                    # log P(codeword) under the product of bit marginals,
                    # discarding the additive normalizer shared by all labels.
                    symbol_scores = F.linear(llr, self.labels)
                    if metrics:
                        bit_llrs.append(llr)
                else:
                    symbol_scores = app
                recovered.append(symbol_scores.softmax(-1) @ points)
                scores.append(symbol_scores)
            latent = torch.cat(recovered, dim=1).reshape_as(z)
            scores = torch.cat(scores, dim=1)
            bits = self.labels[indices]
            if metrics and neural:
                llr = torch.cat(bit_llrs, dim=1)
                bit_loss = F.binary_cross_entropy_with_logits(llr, bits)
                with torch.no_grad():
                    ber = ((llr > 0) != bits.bool()).float().mean(dim=(1, 2))
                    ser = (scores.argmax(dim=-1) != indices).float().mean(dim=1)
            elif metrics:
                bit_loss, ber, ser = self.metrics(scores, bits, indices)
            else:
                bit_loss = ber = ser = None
            return RadioResult(latent, estimated_snr, bit_loss, ber, ser, cqi,
                               tx.abs().square().mean(dim=1), bits, indices, scores)
