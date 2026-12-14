"""V7 receiver extension. Only received channel features reach the refiner."""
import torch
from torch import nn
from torch.nn import functional as F
import bpasdc_v6_engine as core


class ReceiverRefinement(nn.Module):
    def __init__(self, incoming, width=96, depth=4):
        super().__init__()
        self.input = nn.Conv2d(incoming + 3, width, 3, padding=1)
        self.blocks = nn.ModuleList([core.V6Residual(width) for _ in range(depth)])
        self.rate_affine = nn.Embedding(43, 2 * width)
        nn.init.zeros_(self.rate_affine.weight)
        self.mode_affine = nn.ParameterDict({m: nn.Parameter(torch.zeros(2 * width))
                                            for m in ('fast', 'balanced')})
        self.heads = nn.ModuleDict({m: nn.Conv2d(width, 3, 3, padding=1)
                                   for m in ('fast', 'balanced', 'quality')})
        for head in self.heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.depths = {'fast': 1, 'balanced': max(1, depth // 2), 'quality': depth}
        self.width = width

    def forward(self, features, image, c, snr, mode):
        z = F.silu(self.input(torch.cat((features, image.to(features.dtype)), 1)))
        affine = self.rate_affine.weight[int(c) - 6]
        if mode != 'quality':
            affine = affine + self.mode_affine[mode]
        gain, bias = affine.chunk(2)
        z = z * (1 + .1 * torch.tanh(gain))[None, :, None, None] + .1 * bias[None, :, None, None]
        for block in self.blocks[:self.depths[mode]]:
            z = block(z, self.width, snr, c)
        return self.heads[mode](z).float()


class RefinedSlimmableJSCC(core.DepthAdaptiveJSCC):
    def __init__(self, cfg, refine_width=96, refine_depth=4):
        super().__init__(cfg)
        if self.decoder_policy != 'fixed':
            raise ValueError('V7 requires the fixed-width receiver; encoder remains slimmable')
        self.refiner = ReceiverRefinement(self.decoder_stage_maxima[-1], refine_width, refine_depth)
        self.refinement_enabled = True
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def import_v6(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith('refiner.') for k in missing):
            raise ValueError('Source is not an exactly compatible V6/V6.1 transceiver')
        return {'imported_tensors': len(state), 'new_tensors': len(missing),
                'new_head_initialization': 'zero residual; identical initial quality output'}

    def decode(self, z, c, snr):
        if z.shape[1:] != (int(c), 8, 8) or int(c) not in core.CS:
            raise ValueError('Received tensor violates payload accounting')
        mode = self.decoder_mode
        depths, widths = self.decoder_mode_blocks[mode], self.decoder_widths(c)
        y = self.decoder_rate_adapter(self.decoder_input(z, widths[0]), c)
        for stage, (blocks, depth, width, condition) in enumerate(zip(
                self.decoder_groups, depths, widths, self.decoder_conditions)):
            if stage:
                y = F.pixel_shuffle(self.decoder_up[stage-1](y, 4*width), 2)
            y = condition(y, snr, c)
            for index in range(depth):
                y = blocks[index](y, width, snr, c)
                if stage == 0 and index == depth//2 and mode != 'fast' and self.attention8 is not None:
                    y = self.attention8(y, width, snr, c)
            if stage == 1 and mode == 'quality' and self.attention16 is not None:
                y = self.attention16(y, width, snr, c)
            if mode != 'quality':
                y = self.decoder_mode_adapters[mode][stage](y)
        image = (.5 + self.decoder_heads[mode](y, 3)).float()
        if self.refinement_enabled:
            image = image + self.refiner(y, image, c, snr, mode)
        self.last_decoder_execution = dict(mode=mode, blocks=depths, widths=widths,
            refinement_blocks=self.refiner.depths[mode] if self.refinement_enabled else 0)
        return image if self.training else image.clamp(0, 1)


def configure_trainable(model, kind):
    for name, parameter in model.named_parameters():
        if kind == 'receiver':
            allowed = name.startswith('refiner.')
        elif kind == 'exits':
            allowed = name.startswith(('decoder_heads.fast.', 'decoder_heads.balanced.',
                'decoder_mode_adapters.', 'refiner.heads.fast.', 'refiner.heads.balanced.',
                'refiner.mode_affine.'))
        else:
            allowed = True
        parameter.requires_grad_(allowed)


def training_rates(step, count=3):
    """Cover all c6..24 (including BO frontier) plus minimum/maximum/replay."""
    focus = [6, 8, 10, 11, 12, 14, 15, 16, 17, 20, 24]
    values = [focus[step % len(focus)]]
    other = 48 if step % 4 == 0 else (6 if step % 4 == 1 else 6 + (step // 2) % 19)
    if other not in values:
        values.append(other)
    replay = core.CS[(step // 3) % len(core.CS)]
    if replay not in values:
        values.append(replay)
    for c in core.CS:
        if len(values) >= count:
            break
        if c not in values:
            values.append(c)
    return values[:count]
