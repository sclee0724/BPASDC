"""Full state checkpoints, matched validation, and explicit nonfatal rejection."""
import json
import math
import time
from pathlib import Path
import torch
import bpasdc_v6_engine as core
from v7_io import write_json
from v73_losses import configure_trainable, update
from v73_validation import observations, metrics, paired_evidence


def profiles(text):
    values = []
    for part in text.split(','):
        scope, ratio, lr = part.split(':')
        ratio, lr = float(ratio), float(lr)
        if scope not in ('decoder', 'joint') or not 0 <= ratio <= .5 or not 0 < lr <= .001:
            raise ValueError('Expected decoder|joint:task_gradient_ratio[0,.5]:learning_rate(0,.001]')
        values.append(dict(scope=scope, task_ratio=ratio, lr=lr))
    if not values:
        raise ValueError('At least one pilot profile is required')
    return values


def schedule(optimizer, initial, updates, per_epoch, epochs, warmup_epochs):
    progress = updates / max(1, per_epoch)
    warm = max(0., min(warmup_epochs, epochs / 4))
    if warm and progress < warm:
        factor = .2 + .8 * progress / warm
    else:
        t = min(1., max(0., (progress - warm) / max(epochs - warm, 1e-6)))
        factor = .03 + .97 * .5 * (1 + math.cos(math.pi * t))
    for group, start in zip(optimizer.param_groups, initial):
        group['lr'] = start * factor


def make_optimizer(model, stage, args):
    encoder, decoder = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (encoder if name.startswith(('shared.', 'encoder_', 'latent_head.')) else decoder).append(p)
    groups = []
    if encoder:
        groups.append(dict(params=encoder, lr=stage['lr'] * args.encoder_lr_factor, label='encoder'))
    if decoder:
        groups.append(dict(params=decoder, lr=stage['lr'], label='decoder'))
    options = dict(lr=stage['lr'], weight_decay=1e-6)
    options.update(fused=True) if core.DEVICE.type == 'cuda' else options.update(foreach=True)
    return torch.optim.AdamW(groups, **options)


def stage_train(model, classifier, data, cfg, args, stage, baseline, indices,
                fingerprint, stop_after_updates=None):
    folder = Path(cfg.root) / 'transceiver' / stage['name']
    folder.mkdir(parents=True, exist_ok=True)
    last, best, done = folder / 'last.pt', folder / 'best.pt', folder / 'complete.json'
    spec = dict(fingerprint=fingerprint, stage=stage, initial_model_digest=core.model_digest(model))
    scope = configure_trainable(model, stage['scope'])
    if not scope['decoder_backbone_trainable'] or (stage['scope'] == 'joint' and not scope['encoder_trainable']):
        raise RuntimeError('Requested backbone was not unfrozen')
    print('V73_TRAINABLE', json.dumps(dict(stage=stage['name'], **scope)), flush=True)
    if done.exists():
        result = json.loads(done.read_text(encoding='utf-8'))
        if result['spec'] != spec:
            raise ValueError('Completed stage/source recipe changed; choose a new run')
        model.load_state_dict(core.safe_load(best)['model'])
        return result
    optimizer = make_optimizer(model, stage, args)
    initial_lrs = [g['lr'] for g in optimizer.param_groups]
    ema = core.EMA(model, args.ema_decay)
    epoch = cursor = step = stale = 0
    total_loss, best_score = 0., -float('inf')
    history = []
    if not core.checkpoint_exists(best):
        core.atomic_save(dict(spec=spec, model=core.cpu_state(model), best_epoch=0,
                             accepted=False, evidence=None), best)
    if core.checkpoint_exists(last):
        saved = core.safe_load(last)
        if saved['spec'] != spec:
            raise ValueError('Saved stage/source recipe changed; choose a new run')
        model.load_state_dict(saved['model'])
        ema.model.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        epoch, cursor, step, stale = [saved[k] for k in ('epoch', 'cursor', 'step', 'stale')]
        total_loss, best_score, history = [saved[k] for k in ('total_loss', 'best_score', 'history')]
        initial_lrs = saved['initial_lrs']
        core.restore_rng(saved['rng'])
        print('V73_RESUME', stage['name'], 'completed_epochs', epoch, 'cursor', cursor, 'step', step, flush=True)
    ds = core.training_plain_data(data)
    per_epoch = math.ceil(len(ds) / cfg.effective_batch)
    saved_at = time.monotonic()
    this_call_updates = 0

    def save():
        core.atomic_save(dict(spec=spec, model=core.cpu_state(model), ema=core.cpu_state(ema.model),
            optimizer=optimizer.state_dict(), initial_lrs=initial_lrs,
            schedule=dict(step=step, updates_per_epoch=per_epoch, epochs=stage['epochs'], warmup=args.warmup_epochs),
            epoch=epoch, cursor=cursor, step=step, stale=stale, total_loss=total_loss,
            best_score=best_score, history=history, rng=core.rng_state()), last)
        print('V73_CHECKPOINT', str(last), 'completed_epochs', epoch, 'cursor', cursor, flush=True)

    stopped = False
    try:
        while epoch < stage['epochs'] and not stopped:
            start = time.monotonic()
            for x, y in core.epoch_loader(ds, cfg, epoch, cursor):
                schedule(optimizer, initial_lrs, step, per_epoch, stage['epochs'], args.warmup_epochs)
                stats = update(model, ema, optimizer, x, y, classifier, cfg, args,
                               dict(stage, updates_per_epoch=per_epoch), step)
                total_loss += stats['reconstruction_loss'] * len(x)
                cursor += len(x)
                step += 1
                this_call_updates += 1
                if step % args.log_every == 0 or cursor >= len(ds):
                    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if core.DEVICE.type == 'cuda' else 0.
                    print('V73_PROGRESS', json.dumps(dict(stage=stage['name'], epoch=epoch + 1,
                        images=cursor, total_images=len(ds), peak_allocated_gib=peak, **stats)), flush=True)
                if stop_after_updates is not None and this_call_updates >= stop_after_updates:
                    save()
                    raise InterruptedError('Deliberate exact-resume test')
                if core.STOP_REQUESTED or time.monotonic() - saved_at >= args.checkpoint_minutes * 60:
                    save()
                    saved_at = time.monotonic()
                    if core.STOP_REQUESTED:
                        raise KeyboardInterrupt('Stopped after completed optimizer update')
            seconds = time.monotonic() - start
            frequency = args.pilot_validation_every if stage['pilot'] else args.validation_every
            if epoch == 0 or (epoch + 1) % frequency == 0 or epoch + 1 == stage['epochs']:
                improved_check = False
                for source, candidate in (('raw', model), ('ema', ema.model)):
                    obs = observations(candidate, classifier, data, cfg, indices, args.validation_repeats)
                    accepted, evidence = paired_evidence(baseline, obs, args)
                    score = metrics(obs)['score']
                    row = dict(epoch=epoch + 1, source=source, accepted=accepted, **evidence, **metrics(obs))
                    history.append(row)
                    obs.to_csv(folder / f'validation_{epoch + 1:04d}_{source}.csv', index=False)
                    if accepted and score > best_score + 1e-8:
                        best_score = score
                        improved_check = True
                        core.atomic_save(dict(spec=spec, model=core.cpu_state(candidate), best_epoch=epoch + 1,
                            source=source, accepted=True, evidence=evidence, metrics=metrics(obs)), best)
                        obs.to_csv(folder / 'best_validation.csv', index=False)
                    print('V73_VALIDATION', json.dumps(dict(stage=stage['name'], **row)), flush=True)
                stale = 0 if improved_check else stale + 1
                if not stage['pilot'] and epoch + 1 >= args.minimum_main_epochs and stale >= args.patience_checks:
                    stopped = True
            epoch += 1
            cursor = 0
            print('V73_EPOCH', json.dumps(dict(stage=stage['name'], completed_epochs=epoch,
                budget=stage['epochs'], loss=total_loss / len(ds), training_seconds=seconds,
                source_images_per_second=len(ds) / max(seconds, 1e-9),
                learning_rates=[g['lr'] for g in optimizer.param_groups], stale_checks=stale)), flush=True)
            total_loss = 0.
            save()
            saved_at = time.monotonic()
            if core.STOP_REQUESTED:
                raise KeyboardInterrupt('Stopped after epoch checkpoint')
    finally:
        # A large pilot optimizer/EMA is released between candidates.
        del optimizer, ema
    chosen = core.safe_load(best)
    model.load_state_dict(chosen['model'])
    result = dict(spec=spec, scope=scope, completed_epochs=epoch, budget=stage['epochs'],
        best_epoch=chosen['best_epoch'], accepted=chosen['accepted'], evidence=chosen.get('evidence'),
        best_metrics=chosen.get('metrics'), early_stopped=stopped,
        validation_history=history,
        reason='validated_candidate' if chosen['accepted'] else 'no_gain_source_retained')
    write_json(result, done)
    return result
