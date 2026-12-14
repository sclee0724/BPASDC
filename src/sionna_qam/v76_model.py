"""Received-payload semantic refinement with genuinely sliced shared weights.

The existing encoder AND decoder remain slimmable. An additional decoder branch
gets only received z, reconstructed RGB, rate, and receiver-side estimated SNR.
It cannot read a clean image, an encoder feature, a label, or teacher logits.
"""
from v76_io import bootstrap_legacy
bootstrap_legacy()
import torch
from torch import nn
from torch.nn import functional as F
import bpasdc_v6_engine as core
from v74_model import ProtectedSlimmableJSCC


class SlicedResidual(nn.Module):
    def __init__(self, maximum):
        super().__init__()
        self.a = core.SlimConv(maximum, maximum, 3)
        self.b = core.SlimConv(maximum, maximum, 3)

    def forward(self, x, width):
        return x + .1 * self.b(F.silu(self.a(x, width)), width)


class SemanticRefinement(nn.Module):
    def __init__(self, maximum=128):
        super().__init__()
        self.maximum = maximum
        self.payload = core.SlimConv(48, maximum, 3)
        self.up = nn.ModuleList([core.SlimConv(maximum, 4 * maximum, 3) for _ in range(2)])
        self.blocks = nn.ModuleList([SlicedResidual(maximum) for _ in range(3)])
        self.image = core.SlimConv(3, maximum, 3)
        self.output = core.SlimConv(maximum, 3, 3)
        self.rate = nn.Embedding(43, 2 * maximum)
        self.context = nn.Linear(1, 2 * maximum)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.rate.weight)
        nn.init.zeros_(self.context.weight)
        nn.init.zeros_(self.context.bias)

    def active_width(self, mode):
        fraction = dict(slim=.5, balanced=.75, quality=1.)[mode]
        return max(8, min(self.maximum, int(self.maximum * fraction) // 8 * 8))

    def forward(self, received, image, c, snr, mode):
        width = self.active_width(mode)
        value = F.silu(self.payload(received, width))
        sv = core.snr_vector(snr, len(value), value.device)[:, None] / 20
        affine = self.rate.weight[int(c) - 6][None] + self.context(sv)
        gain = 1 + .1 * torch.tanh(affine[:, :width])
        bias = .1 * torch.tanh(affine[:, self.maximum:self.maximum + width])
        value = value * gain[:, :, None, None] + bias[:, :, None, None]
        for stage, block in enumerate(self.blocks):
            if stage:
                value = F.pixel_shuffle(self.up[stage - 1](value, 4 * width), 2)
            if stage == 2:
                value = value + self.image(image.to(value.dtype), width)
            value = block(value, width)
        # Bounded, zero-initialized image residual. This is NOT a fixed-width head.
        return .15 * torch.tanh(self.output(F.silu(value), 3).float())


class SemanticSlimmableJSCC(ProtectedSlimmableJSCC):
    def __init__(self, cfg, refine_width=96, refine_depth=4, adapter_rank=128,
                 semantic_width=128):
        super().__init__(cfg, refine_width, refine_depth, adapter_rank)
        self.semantic_refine = SemanticRefinement(semantic_width)
        self.semantic_enabled = True
        self.encoder_matches_teacher = True
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def import_v75(self, state):
        missing, extra = self.load_state_dict(state, strict=False)
        if extra or any(not name.startswith('semantic_refine.') for name in missing):
            raise ValueError('Expected the exact compatible V74/V75 selected supernet')

    def decode(self, received, c, snr):
        image = super().decode(received, c, snr)
        # Match the bounded source reconstruction used by the frozen teacher;
        # retain an image derivative during decoder polishing.
        if self.training:
            image = image + (image.clamp(0,1)-image).detach()
        if self.semantic_enabled:
            image = image + self.semantic_refine(received, image, c, snr, self.decoder_mode)
        self.last_decoder_execution.update(
            semantic_refinement_width=self.semantic_refine.active_width(self.decoder_mode),
            semantic_refinement_enabled=self.semantic_enabled,
            semantic_refinement_input='received payload and reconstructed RGB only')
        return image if self.training else image.clamp(0, 1)


def configure(model, scope):
    if scope not in ('adapter', 'decoder', 'joint'):
        raise ValueError(scope)
    names = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith('semantic_refine.')
        if scope in ('decoder','joint'):
            enabled |= name.startswith(('decoder_groups.', 'decoder_up.', 'decoder_input.',
                'decoder_conditions.', 'decoder_rate_adapter.', 'budget_blocks.',
                'budget_heads.', 'decoder_budget_affine.', 'refiner.'))
        if scope == 'joint':
            enabled |= name.startswith(('encoder_','latent_head.'))
        # The shared RGB stem and unused V6 heads stay fixed. A separate,
        # conservative joint pilot may adapt the encoder/latent weights.
        parameter.requires_grad_(enabled)
        parameter.grad = None
        if enabled:
            names.append(name)
    if scope=='joint':
        model.encoder_matches_teacher = False
    return dict(scope=scope, trainable_names=names,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),
        encoder_frozen=scope!='joint', encoder_still_runtime_slimmable=True,
        decoder_still_runtime_slimmable=True)

