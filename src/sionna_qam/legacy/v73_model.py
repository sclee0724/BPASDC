"""One weight-sharing encoder/decoder supernet with independent runtime widths.

The largest decoder is an available subnet, never the only deployed decoder.
All profiles execute sliced convolutions; no dense result is merely masked.
Input to decode is only the received payload and receiver-side SNR estimate.
"""
import math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
import bpasdc_v6_engine as core
from v7_model import ReceiverRefinement

MODES = ('slim', 'balanced', 'quality')
STAGE_FRACTIONS = {'slim': (.625, .75, .875),
                   'balanced': (.875, 1., .9375), 'quality': (1., 1., 1.)}
REFINER_FRACTIONS = {'slim': 2 / 3, 'balanced': 5 / 6, 'quality': 1.}


def rounded(value, maximum, attention=False):
    # Research attention keeps head dimensions divisible by eight for CUDA SDPA.
    quantum = 64 if attention and maximum >= 256 and maximum % 64 == 0 else 8
    return min(maximum, max(8, math.ceil(value / quantum) * quantum))


class PackedInputConv(nn.Conv2d):
    """Keep RGB weights at their original positions as feature width shrinks."""
    def forward(self, x, feature_width=None, output_width=None):
        feature_width = self.in_channels - 3 if feature_width is None else feature_width
        output_width = self.out_channels if output_width is None else output_width
        if feature_width == self.in_channels - 3 and output_width == self.out_channels:
            return self._conv_forward(x, self.weight, self.bias)
        weight = torch.cat((self.weight[:output_width, :feature_width],
                            self.weight[:output_width, self.in_channels - 3:]), dim=1)
        return F.conv2d(x, weight, self.bias[:output_width], self.stride, self.padding,
                        self.dilation, self.groups)


class PrefixHeadConv(nn.Conv2d):
    def forward(self, x):
        return F.conv2d(x, self.weight[:, :x.shape[1]], self.bias, self.stride,
                        self.padding, self.dilation, self.groups)


class WidthRefinement(ReceiverRefinement):
    def __init__(self, incoming, width=96, depth=4):
        super().__init__(incoming, width, depth)
        self.input = PackedInputConv(incoming + 3, width, 3, padding=1)
        self.heads = nn.ModuleDict({m: PrefixHeadConv(width, 3, 3, padding=1)
                                   for m in ('fast', 'balanced', 'quality')})
        # New construction without a source also starts with zero image residual.
        for head in self.heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.width_affine = nn.ParameterDict({m: nn.Parameter(torch.zeros(2 * width))
                                              for m in ('slim', 'balanced')})

    def active_width(self, mode):
        return rounded(self.width * REFINER_FRACTIONS[mode], self.width)

    def forward(self, features, image, c, snr, mode):
        width = self.active_width(mode)
        z = F.silu(self.input(torch.cat((features, image.to(features.dtype)), 1),
                              features.shape[1], width))
        affine = self.rate_affine.weight[int(c) - 6]
        if mode != 'quality':
            affine = affine + self.width_affine[mode]
        # Bias begins at MAX width, not active width.
        gain, bias = affine[:width], affine[self.width:self.width + width]
        z = z * (1 + .1 * torch.tanh(gain))[None, :, None, None] + .1 * bias[None, :, None, None]
        for block in self.blocks:
            z = block(z, width, snr, c)
        return self.heads['quality'](z).float()


class SlimmableReceiverJSCC(core.DepthAdaptiveJSCC):
    def __init__(self, cfg, refine_width=96, refine_depth=4):
        super().__init__(cfg)
        self.decoder_policy = 'independent_width'
        self.decoder_mode = 'quality'
        self.refiner = WidthRefinement(self.decoder_stage_maxima[-1], refine_width, refine_depth)
        self.refinement_enabled = True
        self.decoder_budget_affine = nn.ParameterDict({
            f'{mode}_{s}': nn.Parameter(torch.zeros(2 * maximum))
            for mode in ('slim', 'balanced') for s, maximum in enumerate(self.decoder_stage_maxima)})
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def import_source(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        allowed = ('decoder_budget_affine.', 'refiner.width_affine.', 'refiner.')
        if unexpected or any(not k.startswith(allowed) for k in missing):
            raise ValueError('Source is not the compatible V6/V7 transceiver architecture')
        return dict(imported_tensors=len(state), new_tensors=len(missing),
            largest_subnet='identical to original V7 quality when all refiner tensors are present',
            new_parameters='zero budget FiLM; other received-feature-only refiner tensors if absent')

    # Kept for the shared V7-compatible source-loading call site.
    import_v6 = import_source

    def decoder_widths(self, c):
        if int(c) not in core.CS or self.decoder_mode not in MODES:
            raise ValueError('Invalid payload or independently selected decoder width')
        return tuple(rounded(maximum * fraction, maximum, attention=s < 2)
                     for s, (maximum, fraction) in enumerate(zip(
                         self.decoder_stage_maxima, STAGE_FRACTIONS[self.decoder_mode])))

    def set_decoder_mode(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.decoder_mode = mode
        return self

    @contextmanager
    def budget(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        previous = self.decoder_mode
        self.decoder_mode = mode
        try:
            yield self
        finally:
            self.decoder_mode = previous

    def decode(self, z, c, snr):
        if z.shape[1:] != (int(c), 8, 8):
            raise ValueError('Receiver may only see the actually transmitted payload')
        mode, widths = self.decoder_mode, self.decoder_widths(c)
        depths = self.decoder_mode_blocks['quality']  # Protect depth, slim width.
        y = self.decoder_rate_adapter(self.decoder_input(z, widths[0]), c)
        for stage, (blocks, depth, width, condition) in enumerate(zip(
                self.decoder_groups, depths, widths, self.decoder_conditions)):
            if stage:
                y = F.pixel_shuffle(self.decoder_up[stage - 1](y, 4 * width), 2)
            y = condition(y, snr, c)
            if mode != 'quality':
                affine = self.decoder_budget_affine[f'{mode}_{stage}']
                maximum = self.decoder_stage_maxima[stage]
                gain = 1 + .1 * torch.tanh(affine[:width])
                bias = .1 * torch.tanh(affine[maximum:maximum + width])
                y = y * gain.to(y.dtype)[None, :, None, None] + bias.to(y.dtype)[None, :, None, None]
            for index in range(depth):
                y = blocks[index](y, width, snr, c)
                if stage == 0 and index == depth // 2 and self.attention8 is not None:
                    y = self.attention8(y, width, snr, c)
            if stage == 1 and self.attention16 is not None:
                y = self.attention16(y, width, snr, c)
        image = (.5 + self.decoder_heads['quality'](y, 3)).float()
        if self.refinement_enabled:
            image = image + self.refiner(y, image, c, snr, mode)
        self.last_decoder_execution = dict(mode=mode, widths=list(widths), blocks=list(depths),
            refinement_width=self.refiner.active_width(mode), refinement_blocks=len(self.refiner.blocks),
            dense_then_mask=False)
        return image if self.training else image.clamp(0, 1)


@torch.no_grad()
def executed_compute(model, c, mode):
    """Count executed conv and attention MACs. Excludes FiLM/normalization/etc."""
    values = dict(encoder=0, decoder=0)
    hooks = []
    def hook(name):
        def count(module, args, output):
            x = args[0]
            kernel = module.weight.shape[-1]
            macs = int(output.shape[0] * output.shape[2] * output.shape[3]
                       * output.shape[1] * x.shape[1] * kernel * kernel)
            side = 'decoder' if name.startswith(('decoder_', 'attention', 'refiner.')) else 'encoder'
            values[side] += macs
        return count
    for name, module in model.named_modules():
        if isinstance(module, (core.SlimConv, nn.Conv2d)):
            hooks.append(module.register_forward_hook(hook(name)))
    training, rng = model.training, core.rng_state()
    device = next(model.parameters()).device
    try:
        model.eval()
        with model.budget(mode), torch.inference_mode():
            model(torch.zeros(1, 3, 32, 32, device=device), c, 15., 'awgn')
            execution = dict(model.last_decoder_execution)
        values['decoder'] += sum(m.last_attention_macs for m in model.modules()
                                 if isinstance(m, core.V5SpatialAttention))
    finally:
        for h in hooks:
            h.remove()
        model.train(training)
        core.restore_rng(rng)
    return dict(c=c, encoder_macs=values['encoder'], decoder_macs=values['decoder'],
                total_conv_attention_flops=2 * sum(values.values()), **execution,
                scope='executed conv + attention MACs; excludes FiLM/norm/elementwise ops')
