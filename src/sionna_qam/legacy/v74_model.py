"""Shared prefix decoder with protected maximum-width path and trainable budgets.

The reference teacher is training-only. Every deployed budget executes actual
prefix convolutions, at full depth, plus small receiver-local budget adapters.
No encoder feature bypasses the physical channel.
"""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
import bpasdc_v6_engine as core
from v73_model import SlimmableReceiverJSCC, MODES


BRANCH_PREFIXES = ('budget_blocks.', 'budget_heads.', 'decoder_budget_affine.', 'refiner.width_affine.')


class BudgetResidual(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        rank = min(rank, width)
        self.down = nn.Conv2d(width, rank, 1)
        self.spatial = nn.Conv2d(rank, rank, 3, padding=1)
        self.up = nn.Conv2d(rank, width, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        # The budget's width is fixed when the module is constructed. No dense
        # maximum-width output is calculated and subsequently masked.
        return x + self.up(F.silu(self.spatial(F.silu(self.down(x)))))


def consistent_attention(module, x, width, snr, c):
    """Preserve the pretrained head dimension, and slice whole heads."""
    b, _, h, w = x.shape
    head_dim = module.q.max_in // module.heads
    if width % head_dim:
        raise ValueError('Budget width must preserve complete pretrained attention heads')
    heads = width // head_dim
    y = module.condition(x, snr, c)
    def project(conv):
        return conv(y, width).flatten(2).reshape(b, heads, head_dim, h*w).transpose(-2, -1)
    q, k, v = project(module.q), project(module.k), project(module.v)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False)
    y = y.transpose(-2, -1).reshape(b, width, h, w)
    module.last_attention_macs = 2*b*(h*w)**2*width
    return x + .1*module.projection(y, width)


class ProtectedSlimmableJSCC(SlimmableReceiverJSCC):
    def __init__(self, cfg, refine_width=96, refine_depth=4, adapter_rank=128):
        super().__init__(cfg, refine_width, refine_depth)
        self.budget_blocks = nn.ModuleDict()
        self.budget_heads = nn.ModuleDict()
        for mode in ('slim', 'balanced'):
            with self.budget(mode):
                widths = self.decoder_widths(48)
            self.budget_blocks[mode] = nn.ModuleList([
                nn.ModuleList([BudgetResidual(w, max(8, adapter_rank // (2**s)))
                               for _ in range(len(blocks)+1)])
                for s, (w, blocks) in enumerate(zip(widths, self.decoder_groups))])
            head = nn.Conv2d(widths[-1], 3, 3, padding=1)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.budget_heads[mode] = head
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def import_source(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        allowed = ('budget_blocks.', 'budget_heads.', 'decoder_budget_affine.', 'refiner.')
        if unexpected or any(not k.startswith(allowed) for k in missing):
            raise ValueError('Expected compatible V7 source weights, not an incompatible previous experiment')
        return dict(imported_tensors=len(state), new_tensors=len(missing),
                    quality_path='same V7 operations and pretrained head layout',
                    narrow_path='whole attention heads + deep budget residuals')

    def decode(self, z, c, snr):
        if self.decoder_mode == 'quality':
            return super().decode(z, c, snr)
        if z.shape[1:] != (int(c), 8, 8):
            raise ValueError('Only transmitted, received payload may enter the decoder')
        mode, widths = self.decoder_mode, self.decoder_widths(c)
        y = self.decoder_rate_adapter(self.decoder_input(z, widths[0]), c)
        for stage, (blocks, width, condition, adapters) in enumerate(zip(
                self.decoder_groups, widths, self.decoder_conditions, self.budget_blocks[mode])):
            if stage:
                y = F.pixel_shuffle(self.decoder_up[stage-1](y, 4*width), 2)
            y = condition(y, snr, c)
            affine = self.decoder_budget_affine[f'{mode}_{stage}']
            maximum = self.decoder_stage_maxima[stage]
            gain = 1 + .1*torch.tanh(affine[:width])
            bias = .1*torch.tanh(affine[maximum:maximum+width])
            y = y*gain.to(y.dtype)[None,:,None,None] + bias.to(y.dtype)[None,:,None,None]
            y = adapters[0](y)
            for i, block in enumerate(blocks):
                y = block(y, width, snr, c)
                if stage == 0 and i == len(blocks)//2 and self.attention8 is not None:
                    y = consistent_attention(self.attention8, y, width, snr, c)
                y = adapters[i+1](y)
            if stage == 1 and self.attention16 is not None:
                y = consistent_attention(self.attention16, y, width, snr, c)
        image = (.5 + self.decoder_heads['quality'](y, 3)).float()
        image = image + self.refiner(y, image, c, snr, mode) + self.budget_heads[mode](y).float()
        self.last_decoder_execution = dict(mode=mode, widths=list(widths),
            blocks=list(self.decoder_mode_blocks['quality']), refinement_width=self.refiner.active_width(mode),
            refinement_blocks=len(self.refiner.blocks), dense_then_mask=False,
            attention_head_dimension_preserved=True)
        return image if self.training else image.clamp(0,1)


def protected_digest(model):
    """All tensors used by the quality path, including otherwise frozen buffers."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not name.startswith(BRANCH_PREFIXES):
            h.update(name.encode())
            h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def configure_trainable(model, kind, encoder_factor=.1):
    if kind not in ('quality','width'):raise ValueError('Training kind must be quality or width')
    names=[]
    for name,p in model.named_parameters():
        branch = name.startswith(BRANCH_PREFIXES)
        unused = name.startswith(('decoder_heads.fast.','decoder_heads.balanced.',
            'decoder_mode_adapters.','refiner.heads.fast.','refiner.heads.balanced.','refiner.mode_affine.'))
        enabled = branch if kind == 'width' else (not branch and not unused)
        p.requires_grad_(enabled)
        p.grad=None
        if enabled:names.append(name)
    return dict(kind=kind, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),
        protected_quality_path=(kind=='width'), trainable_tensor_names=names)


@torch.no_grad()
def executed_compute(model,c,mode):
    values=dict(encoder=0,decoder=0);hooks=[]
    def hook(name):
        def count(module,args,out):
            x=args[0];kernel=module.weight.shape[-1]
            groups=getattr(module,'groups',1)
            macs=int(out.shape[0]*out.shape[2]*out.shape[3]*out.shape[1]*x.shape[1]//groups*kernel*kernel)
            side='decoder' if name.startswith(('decoder_','attention','refiner.','budget_')) else 'encoder'
            values[side]+=macs
        return count
    for name,module in model.named_modules():
        if isinstance(module,(core.SlimConv,nn.Conv2d)):hooks.append(module.register_forward_hook(hook(name)))
    training,rng=model.training,core.rng_state();device=next(model.parameters()).device
    try:
        model.eval()
        with model.budget(mode),torch.inference_mode():
            model(torch.zeros(1,3,32,32,device=device),c,15.,'awgn')
            execution=dict(model.last_decoder_execution)
        values['decoder']+=sum(m.last_attention_macs for m in model.modules() if isinstance(m,core.V5SpatialAttention))
    finally:
        for h in hooks:h.remove()
        model.train(training);core.restore_rng(rng)
    return dict(c=c,encoder_macs=values['encoder'],decoder_macs=values['decoder'],
        total_conv_attention_flops=2*sum(values.values()),**execution,
        scope='executed convolution + attention MACs, including all budget adapters; not measured latency')
