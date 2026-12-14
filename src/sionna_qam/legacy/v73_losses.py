"""Full-backbone repair with paired augmentation and bounded task gradients.

The image-gradient projection is an optimization heuristic, not a guarantee that
an AdamW step or a validation metric improves. Independent validation is required.
The deployed model has no additional inputs or source-derived receiver features.
"""
import math
import torch
from torch.nn import functional as F
import bpasdc_v6_engine as core


def configure_trainable(model, scope):
    if scope not in ('decoder', 'joint'):
        raise ValueError('V7.3 scope must open the decoder backbone or both backbones')
    names = []
    for name, p in model.named_parameters():
        inactive = name.startswith(('decoder_heads.fast.', 'decoder_heads.balanced.',
            'decoder_mode_adapters.', 'refiner.heads.fast.', 'refiner.heads.balanced.',
            'refiner.mode_affine.'))
        receiver = name.startswith(('decoder_', 'attention', 'refiner.'))
        enabled = not inactive and (scope == 'joint' or receiver)
        p.requires_grad_(enabled)
        p.grad = None
        if enabled:
            names.append(name)
    return dict(scope=scope, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()),
        encoder_trainable=any(n.startswith(('shared.', 'encoder_', 'latent_head.')) for n in names),
        decoder_backbone_trainable=any(n.startswith('decoder_groups.') for n in names))


def training_rates(step, count=2):
    # Every 12 steps cover the benchmark low rates twice and replay high rate.
    # A second cyclic rate covers every intermediate c=6..48, including BO actions.
    focus = [6, 8, 12, 16, 6, 8, 12, 16, 20, 24, 32, 48]
    if count == 1:
        return [focus[(step // 2) % len(focus)] if step % 2 == 0 else 6 + ((step // 2) * 17) % 43]
    selected = [focus[step % len(focus)]]
    candidates = [48 if step % 4 == 0 else 6 + (step * 17) % 43,
                  6 + (step * 13 + 9) % 43] + list(range(6, 49))
    for c in candidates:
        if c not in selected:
            selected.append(c)
        if len(selected) >= count:
            break
    return selected[:count]


def paired_augmentation(x, crop=4):
    """The same crop/flip is the encoder input and reconstruction target."""
    if crop:
        padded = F.pad(x, (crop, crop, crop, crop), mode='reflect')
        offsets = torch.randint(0, 2 * crop + 1, (len(x), 2), device=x.device)
        ii = torch.arange(len(x), device=x.device)[:, None, None]
        yy = offsets[:, 0, None, None] + torch.arange(32, device=x.device)[None, :, None]
        xx = offsets[:, 1, None, None] + torch.arange(32, device=x.device)[None, None, :]
        x = padded.permute(0, 2, 3, 1)[ii, yy, xx].permute(0, 3, 1, 2).contiguous()
    flip = torch.rand(len(x), device=x.device) < .5
    return torch.where(flip[:, None, None, None], x.flip(-1), x)


def visible_image(image):
    return image + (image.clamp(0, 1) - image).detach()


def task_targets(classifier, x):
    if classifier.training or any(p.requires_grad for p in classifier.parameters()):
        raise ValueError('Evaluation classifier must remain frozen')
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        logits = classifier(x.float())
        _, features = core.classifier_semantics(classifier, x.float())
    return logits.detach(), features.detach()


def task_loss(classifier, image, y, targets):
    clean_logits, clean_features = targets
    with torch.autocast(image.device.type, enabled=False):
        image = visible_image(image.float())
        logits = classifier(image)  # Exact frozen evaluation policy, including TTA.
        _, features = core.classifier_semantics(classifier, image)
        kl = F.kl_div(F.log_softmax(logits / 2, 1),
                      F.softmax(clean_logits / 2, 1), reduction='batchmean') * 4
        feature = (features - clean_features).square().flatten(1).mean(1).mean()
        ce = F.cross_entropy(logits, y, label_smoothing=.05)
        return .5 * kl + .5 * feature + .1 * ce


def reconstruction_loss(rec, target):
    # Per-image log-MSE retains attention to clean/high-SNR examples. The small
    # pyramid/edge terms supervise spatial structure without inventing a GAN loss.
    pixel = core.reconstruction_loss(core.mse_each(rec, target), .15)
    pyramid = sum(F.mse_loss(F.avg_pool2d(rec.float(), s), F.avg_pool2d(target.float(), s))
                  for s in (2, 4))
    edge = (F.mse_loss(rec[:, :, 1:].float() - rec[:, :, :-1].float(),
                       target[:, :, 1:] - target[:, :, :-1])
            + F.mse_loss(rec[:, :, :, 1:].float() - rec[:, :, :, :-1].float(),
                         target[:, :, :, 1:] - target[:, :, :, :-1]))
    return pixel + .05 * pyramid + .01 * edge


def bounded_task_gradient(reconstruction, semantic, image, ratio):
    """Add a per-image bounded, non-conflicting task direction at decoder output.

    This avoids two complete 66M-parameter gradient lists and performs one model
    backward per rate. It is NOT PCGrad on parameters or a finite-step guarantee.
    """
    r = torch.autograd.grad(reconstruction, image, retain_graph=False)[0].float()
    if semantic is None or ratio == 0:
        return r, dict(task_gradient_ratio=0., conflicting_image_fraction=0.)
    s = torch.autograd.grad(semantic, image, retain_graph=False)[0].float()
    flat_r, flat_s = r.flatten(1), s.flatten(1)
    rr = flat_r.square().sum(1)
    dot = (flat_r * flat_s).sum(1)
    projection = dot.clamp(max=0) / rr.clamp_min(1e-24)
    s = s - projection[:, None, None, None] * r
    ss = s.flatten(1).square().sum(1)
    scale = (ratio * torch.sqrt(rr / ss.clamp_min(1e-24))).clamp(max=1.)
    scale = torch.where(ss > 1e-24, scale, torch.zeros_like(scale))
    addition = scale[:, None, None, None] * s
    combined = r + addition
    realized = torch.sqrt(addition.flatten(1).square().sum(1) / rr.clamp_min(1e-24))
    return combined, dict(task_gradient_ratio=float(realized.max()),
                         conflicting_image_fraction=float((dot < 0).float().mean()))


def update(model, ema, optimizer, x, y, classifier, cfg, args, stage, step):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rates = training_rates(step, args.rates_per_step)
    total, task_total, fractions = 0., 0., 0.
    largest_ratio, conflict = 0., 0.
    all_modes = ('quality', 'slim', 'balanced') if args.sandwich_modes == 3 else (
        'quality', ('slim', 'balanced')[step % 2])
    ramp = min(1., (step + 1) / max(1., args.width_warmup_epochs * stage.get('updates_per_epoch', 1)))
    weights = {'quality': 1 - .5 * ramp}
    if args.sandwich_modes == 3:
        weights.update(slim=.3 * ramp, balanced=.2 * ramp)
    else:
        weights[all_modes[1]] = .5 * ramp
    for lo in range(0, len(x), cfg.batch):
        xi = paired_augmentation(x[lo:lo + cfg.batch].to(core.DEVICE, non_blocking=True), args.crop_padding)
        yi = y[lo:lo + cfg.batch].to(core.DEVICE, non_blocking=True)
        snr = torch.rand(len(xi), device=xi.device) * 20
        control = torch.where(torch.rand_like(snr) < .5, 15., 20.)
        snr = torch.where(torch.rand_like(snr) < .5, control, snr)
        noise = torch.randn(len(xi), 32 * 48, 2, device=xi.device)
        h = torch.randn(len(xi), 1, 2, device=xi.device) / math.sqrt(2)
        pilots = torch.randn(len(xi), cfg.pilot_symbols, 2, device=xi.device)
        n_sem = min(args.semantic_images, len(xi))
        targets = task_targets(classifier, xi[:n_sem]) if stage['task_ratio'] else None
        for c in rates:
            teacher = None
            for mode in all_modes:
                model.decoder_mode = mode
                with core.v5_amp(cfg):
                    rec = model(xi, c, snr, cfg.train_channel, noise[:, :32 * c], h, pilots).float()
                    distortion = reconstruction_loss(rec, xi)
                    if mode == 'quality':
                        teacher = rec.detach()
                    else:
                        better = (core.mse_each(teacher, xi) < core.mse_each(rec.detach(), xi)).float()
                        distortion = distortion + args.width_distill_weight * (
                            core.mse_each(rec, teacher) * better).mean()
                semantic = task_loss(classifier, rec[:n_sem], yi[:n_sem], targets) if targets is not None else None
                gradient, stats = bounded_task_gradient(distortion, semantic, rec, stage['task_ratio'])
                fraction = len(xi) / len(x) / len(rates) * weights[mode]
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError('Nonfinite V7.3 output gradient')
                rec.backward(gradient * fraction)
                total += float(distortion.detach()) * fraction
                task_total += (float(semantic.detach()) if semantic is not None else 0.) * fraction
                conflict += stats['conflicting_image_fraction'] * fraction
                largest_ratio = max(largest_ratio, stats['task_gradient_ratio'])
                fractions += fraction
    model.decoder_mode = 'quality'
    parameters = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step()
    ema.update(model)
    return dict(reconstruction_loss=total, task_loss=task_total, task_gradient_ratio_max=largest_ratio,
                conflicting_image_fraction=conflict / fractions, gradient_norm_before_clip=float(norm),
                rates=rates, source_images=len(x), rate_forwards=len(rates),
                decoder_modes=list(all_modes), subnet_combinations=len(rates) * len(all_modes),
                micro_batches=math.ceil(len(x) / cfg.batch),
                subnet_forwards=len(rates) * len(all_modes) * math.ceil(len(x) / cfg.batch), width_ramp=ramp)
