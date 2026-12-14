"""Uncoded, fixed Gray QAM physical layer for the BPASDC complex latent.

The nominal SNR is Es/N0 for the unit-energy reference constellation.
The transmitted symbol energy is also recorded because a source encoder
generally does not visit QAM points with equal probability.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from sionna.phy.channel import AWGN
from sionna.phy.mapping import Constellation, Mapper, SymbolDemapper
from sionna.phy.utils import complex_normal


def _sionna_device_name(device):
    device = torch.device(device)
    # Sionna checks device names against indexed CUDA devices.
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return str(device)


@dataclass
class RadioResult:
    latent: Tensor
    snr_db: Tensor
    bit_loss: Tensor | None
    bit_error_rate: Tensor | None
    symbol_error_rate: Tensor | None
    cqi_db: Tensor
    transmit_power: Tensor
    tx_bits: Tensor
    tx_indices: Tensor
    symbol_logits: Tensor


class SionnaChannel(nn.Module):
    """Shared pilot-aided channel and paired full-width randomness."""

    def __init__(self, device, pilot_symbols):
        super().__init__()
        if pilot_symbols < 2:
            raise ValueError("At least two received pilots are needed for pilot CQI")
        self.pilot_symbols = pilot_symbols
        self.awgn = AWGN(precision="single", device=_sionna_device_name(device))

    @torch.no_grad()
    def draws(self, batch, device, seed, max_c=48):
        """Allocate full-width panels once, then slice by image and active c.

        Use Sionna's generator-aware unit complex Gaussian for both AWGN and
        the single tap of slow Rayleigh. Payload/pilot draws are converted to
        unit variance per real dimension for compatibility with V76.
        """
        device = _sionna_device_name(device)
        rng = torch.Generator(device=device).manual_seed(int(seed))
        h = complex_normal((batch, 1), precision="single", device=device, generator=rng)
        n = complex_normal((batch, 32 * max_c), precision="single", device=device, generator=rng)
        pn = complex_normal((batch, self.pilot_symbols), precision="single", device=device, generator=rng)
        return torch.view_as_real(n) * math.sqrt(2), torch.view_as_real(h), torch.view_as_real(pn) * math.sqrt(2)

    def _observations(self, tx, noise_power, channel, noise, h, pilot_noise):
        if channel == "rayleigh":
            if h is None:
                h = complex_normal((len(tx), 1), precision="single", device=str(tx.device))
            physical_h = self._as_complex(h)
        elif channel == "awgn":
            physical_h = torch.ones_like(tx[:, :1])
        else:
            raise ValueError(f"Unknown channel: {channel}")

        payload = tx * physical_h
        pilots = physical_h.expand(-1, self.pilot_symbols)
        if noise is None or pilot_noise is None:
            combined = self.awgn(torch.cat((payload, pilots), dim=1), noise_power)
        sigma = (noise_power * .5).sqrt()
        received = (combined[:, :tx.shape[1]] if noise is None else
                    payload + self._as_complex(noise[:, :tx.shape[1]]) * sigma)
        received_pilots = (combined[:, tx.shape[1]:] if pilot_noise is None else
                           pilots + self._as_complex(pilot_noise) * sigma)
        return received, received_pilots

    @staticmethod
    def _as_complex(data):
        if torch.is_complex(data):
            return data.to(torch.complex64)
        return torch.view_as_complex(data.float().contiguous())


class SionnaQAM(SionnaChannel):
    """Map each I/Q pair to one QAM use and return a soft receive latent."""

    def __init__(self, bits_per_symbol=4, device="cpu", pilot_symbols=16):
        super().__init__(device, pilot_symbols)
        if bits_per_symbol not in (4, 6):
            raise ValueError("Use 4 or 6 bits per symbol (16-QAM or 64-QAM)")
        device = _sionna_device_name(device)
        self.bits_per_symbol = bits_per_symbol
        order = 2**bits_per_symbol
        constellation = Constellation("qam", bits_per_symbol, precision="single", device=device)
        self.mapper = Mapper(constellation=constellation, precision="single", device=device)
        self.app = SymbolDemapper(constellation=constellation, precision="single", device=device)

        points = constellation().detach()
        levels = torch.unique(points.real, sorted=True)
        self.level_count = len(levels)
        # Position-to-label mapping comes from Sionna's table. Only the
        # two independent axis quantization operations are approximated by STE.
        row = torch.searchsorted(levels, points.real.contiguous())
        col = torch.searchsorted(levels, points.imag.contiguous())
        grid = torch.empty(order, device=device, dtype=torch.long)
        indices = torch.arange(order, dtype=torch.long, device=device)
        grid[row * self.level_count + col] = indices
        shifts = torch.arange(bits_per_symbol - 1, -1, -1, device=device)
        labels = (indices[:, None] >> shifts[None, :]) & 1
        self.register_buffer("points", points.clone(), persistent=False)
        self.register_buffer("axis_low", levels[0], persistent=False)
        self.register_buffer("axis_step", levels[1] - levels[0], persistent=False)
        self.register_buffer("position_to_label", grid, persistent=False)
        self.register_buffer("labels", labels, persistent=False)
        self.register_buffer("label_zero", torch.stack([indices[labels[:, k] == 0]
                                                        for k in range(bits_per_symbol)], -1), persistent=False)
        self.register_buffer("label_one", torch.stack([indices[labels[:, k] == 1]
                                                       for k in range(bits_per_symbol)], -1), persistent=False)

        self.receiver = nn.Sequential(
            nn.Linear(4, 32, device=device), nn.SiLU(),
            nn.Linear(32, 32, device=device), nn.SiLU(),
            nn.Linear(32, order, device=device),
        )
        nn.init.zeros_(self.receiver[-1].weight)
        nn.init.zeros_(self.receiver[-1].bias)

    def _transmit(self, z):
        pairs = z.float().flatten(1).reshape(len(z), -1, 2)
        source = torch.view_as_complex(pairs.contiguous())
        fixed = ((pairs.detach() - self.axis_low) / self.axis_step).round().long()
        fixed = fixed.clamp(0, self.level_count - 1)
        indices = self.position_to_label[fixed[..., 0] * self.level_count + fixed[..., 1]]
        bits = self.labels[indices]
        mapped = self.mapper(bits.flatten(1))
        # The physical signal contains exact constellation points. The
        # encoder sees the local identity derivative of the quantizer.
        return mapped + (source - source.detach()), indices, bits

    def metrics(self, symbol_logits, tx_bits, tx_indices, *, loss=True):
        # Sionna labels use log P(bit=1)/P(bit=0). Taking bit decisions from
        # log marginals is different from taking bits of the MAP symbol.
        logits0 = torch.logsumexp(symbol_logits[..., self.label_zero], dim=-2)
        logits1 = torch.logsumexp(symbol_logits[..., self.label_one], dim=-2)
        llr = logits1 - logits0
        bit_loss = F.binary_cross_entropy_with_logits(llr, tx_bits.float()) if loss else None
        with torch.no_grad():
            ber = ((llr > 0) != tx_bits.bool()).float().mean(dim=(1, 2))
            ser = (symbol_logits.argmax(dim=-1) != tx_indices).float().mean(dim=1)
        return bit_loss, ber, ser

    def forward(self, z, snr_db, channel, noise=None, h=None, pilot_noise=None, *, neural=True, metrics=True):
        if z.ndim != 4 or z.shape[-2:] != (8, 8):
            raise ValueError("Expected BPASDC latent with shape [batch, c, 8, 8]")
        with torch.autocast(z.device.type, enabled=False):
            snr_db = torch.as_tensor(snr_db, device=z.device, dtype=torch.float32).reshape(-1)
            if snr_db.numel() not in (1, len(z)):
                raise ValueError("Nominal SNR must be scalar or one value per image")
            snr_db = snr_db.expand(len(z))
            noise_power = torch.pow(10.0, -snr_db[:, None] / 10.0)
            tx, indices, bits = self._transmit(z)
            y, yp = self._observations(tx, noise_power, channel, noise, h, pilot_noise)
            estimate = yp.mean(dim=1, keepdim=True)
            power = estimate.abs().square().clamp_min(1e-7)
            pilot_variance = (yp - estimate).abs().square().sum(dim=1) / (self.pilot_symbols - 1)
            cqi_db = (10 * torch.log10(power[:, 0] / pilot_variance.clamp_min(1e-8))).clamp(-40, 40)
            estimated_snr_db = (snr_db + 10 * torch.log10(power[:, 0].clamp_min(1e-5))).clamp(-15, 30)
            matched = y * estimate.conj()
            unbiased = matched / power
            # LS channel estimation error adds about N0/P for unit-energy QAM.
            # Only pilot observations, not the true fading coefficient, reach the demapper.
            effective_noise = (noise_power * (1 + 1 / self.pilot_symbols) / power).clamp_min(1e-7)
            logits = self.app(unbiased, effective_noise)
            if neural:
                mmse = matched / (power + noise_power)
                features = torch.stack((mmse.real, mmse.imag,
                    (-effective_noise.log10()).expand_as(mmse.real) / 3,
                    power.log10().expand_as(mmse.real) / 3), dim=-1)
                logits = logits + 4 * torch.tanh(self.receiver(features))
            posterior = torch.softmax(logits, dim=-1)
            # Decode with a posterior expected I/Q pair, which retains uncertainty.
            real = (posterior * self.points.real).sum(-1)
            imag = (posterior * self.points.imag).sum(-1)
            latent = torch.stack((real, imag), dim=-1).reshape_as(z)
            tx_power = tx.abs().square().mean(dim=1)
            if metrics:
                bit_loss, ber, ser = self.metrics(logits, bits, indices)
            else:
                bit_loss = ber = ser = None
            return RadioResult(latent, estimated_snr_db, bit_loss, ber, ser, cqi_db,
                               tx_power, bits, indices, logits)
