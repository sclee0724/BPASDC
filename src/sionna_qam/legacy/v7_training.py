"""Resumable V7 training; selection uses neural validation, never test images."""
import copy
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import bpasdc_v6_engine as core
from v7_io import write_json
from v7_model import configure_trainable, training_rates


class GroupCosine:
    def __init__(self, optimizer, epochs):
        self.optimizer, self.epochs = optimizer, epochs
        self.initial = [g['lr'] for g in optimizer.param_groups]
        self.epoch = 0

    def step(self, epoch):
        self.epoch = epoch
        ratio = min(1., epoch / self.epochs)
        for group, start in zip(self.optimizer.param_groups, self.initial):
            low = min(start, 1e-6)
            group['lr'] = low + .5 * (start-low) * (1+math.cos(math.pi*ratio))

    def state_dict(self):
        return dict(initial=self.initial, epoch=self.epoch, epochs=self.epochs)

    def load_state_dict(self, state):
        if state['initial'] != self.initial or state['epochs'] != self.epochs:
            raise ValueError('Schedule changed; use a new run name')
        self.step(state['epoch'])


@torch.inference_mode()
def panel(model, classifier, data, cfg, modes=('quality',)):
    rows = []
    old = model.decoder_mode
    try:
        for mode in modes:
            model.decoder_mode = mode
            if cfg.profile == 'debug':
                grids = [([12, 48], [15.])]
            elif mode == 'quality':
                grids = [(core.BENCH_CS, core.SNRS), ([11, 15, 17, 24, 48], [15., 20.])]
            else:
                grids = [([12, 24, 48], [15.])]
            frame = pd.concat([core.evaluate_grid(model, classifier, data['val'], cfg, cfg.train_channel,
                1, cfg.val_images, rates, snrs) for rates, snrs in grids], ignore_index=True)
            frame['decoder_mode'] = mode
            rows.append(frame)
    finally:
        model.decoder_mode = old
    return pd.concat(rows, ignore_index=True)


def panel_metrics(frame):
    q = frame[frame.decoder_mode == 'quality']
    focus = q[q.c <= 24]
    if focus.empty:
        focus = q
    return dict(mean_psnr_db=float(focus.mean_image_psnr_db.mean()),
                mean_accuracy=float(focus.accuracy.mean()),
                score=float(focus.mean_image_psnr_db.mean() + 20*focus.accuracy.mean()))


def validation_guard(baseline, candidate, max_psnr_loss=.3):
    keys = ['channel', 'c', 'snr_db', 'decoder_mode']
    a = baseline[baseline.decoder_mode == 'quality'].set_index(keys)
    b = candidate[candidate.decoder_mode == 'quality'].set_index(keys)
    if set(a.index) != set(b.index) or a.index.has_duplicates or b.index.has_duplicates:
        raise ValueError('Candidate and baseline must cover identical validation points')
    delta = b[['mean_image_psnr_db', 'accuracy']] - a[['mean_image_psnr_db', 'accuracy']]
    seed = delta.loc[[k for k in delta.index if k[1] == 48]]
    checks = dict(worst_psnr_change=float(delta.mean_image_psnr_db.min()),
                  mean_accuracy_change=float(delta.accuracy.mean()),
                  seed_accuracy_change=float(seed.accuracy.min()) if len(seed) else 0.)
    passed = (checks['worst_psnr_change'] >= -max_psnr_loss
              and checks['mean_accuracy_change'] >= -.002
              and checks['seed_accuracy_change'] >= -.005)
    return passed, checks


def semantic_outputs(classifier, image, views):
    logits, features = core.classifier_semantics(classifier, image)
    if views == 2:
        flipped, _ = core.classifier_semantics(classifier, image.flip(-1))
        logits = .5*(logits+flipped)
    return logits, features


def gradient_balanced_loss(reconstruction, semantic, image, ratio):
    """Balance gradients at the reconstructed image; coefficient is detached."""
    gr = torch.autograd.grad(reconstruction, image, retain_graph=True)[0].detach().float()
    gs = torch.autograd.grad(semantic, image, retain_graph=True)[0].detach().float()
    coefficient = (ratio * gr.norm() / gs.norm().clamp_min(1e-12)).clamp(0., .03).detach()
    return reconstruction + coefficient*semantic, coefficient


def update(model, ema, optimizer, x, y, classifier, cfg, args, stage, step):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    old_mode = model.decoder_mode
    rates = training_rates(step, args.rates_per_step)
    total, semantic_scale = 0., 0.
    try:
        for lo in range(0, len(x), cfg.batch):
            xi = x[lo:lo+cfg.batch].to(core.DEVICE, non_blocking=True)
            yi = y[lo:lo+cfg.batch].to(core.DEVICE, non_blocking=True)
            flips = torch.rand(len(xi), device=xi.device) < .5
            xi = torch.where(flips[:, None, None, None], xi.flip(-1), xi)
            # Retain the entire SNR range and devote half the batch to control contexts.
            snr = torch.rand(len(xi), device=xi.device) * 20
            focus = torch.rand(len(xi), device=xi.device) < .5
            control_snr = torch.where(torch.rand(len(xi), device=xi.device) < .5, 15., 20.)
            snr = torch.where(focus, control_snr + torch.randn_like(snr)*.5, snr).clamp(0, 20)
            noise = torch.randn(len(xi), 32*48, 2, device=xi.device)
            h = torch.randn(len(xi), 1, 2, device=xi.device)/math.sqrt(2)
            pilots = torch.randn(len(xi), cfg.pilot_symbols, 2, device=xi.device)
            count = min(args.semantic_images, len(xi))
            clean_logits = clean_features = None
            if stage['semantic_ratio'] > 0:
                with torch.no_grad(), core.v5_amp(cfg):
                    clean_logits, clean_features = semantic_outputs(classifier, xi[:count], args.semantic_views)
                    clean_logits, clean_features = clean_logits.detach(), clean_features.detach()
            teacher = None
            if step % 4 == 0 or stage['kind'] == 'exits':
                with torch.no_grad(), core.v5_amp(cfg):
                    ema.model.decoder_mode = 'quality'
                    teacher = ema.model(xi, 48, snr, cfg.train_channel, noise, h, pilots).detach()
            for index, c in enumerate(rates):
                model.decoder_mode = ('fast', 'balanced')[(step+index) % 2] if stage['kind'] == 'exits' else 'quality'
                with core.v5_amp(cfg):
                    rec = model(xi, c, snr, cfg.train_channel, noise[:, :32*c], h, pilots)
                    errors = core.mse_each(rec, xi)
                    reconstruction = core.reconstruction_loss(errors, .15)
                    if teacher is not None:
                        better = (core.mse_each(teacher, xi) < errors.detach()).float()
                        reconstruction = reconstruction + .05*(core.mse_each(rec, teacher)*better).mean()
                    loss = reconstruction
                    if clean_logits is not None:
                        logits, features = semantic_outputs(classifier, rec[:count].float(), args.semantic_views)
                        semantic = (.4*F.cross_entropy(logits.float(), yi[:count])
                            + .6*F.kl_div(F.log_softmax(logits.float()/2, 1),
                                F.softmax(clean_logits.float()/2, 1), reduction='batchmean')*4
                            + .02*(features.float()-clean_features.float()).square().mean())
                        loss, coefficient = gradient_balanced_loss(reconstruction, semantic, rec, stage['semantic_ratio'])
                        semantic_scale += float(coefficient) * len(xi)/len(x)/len(rates)
                    loss = loss * len(xi)/len(x)/len(rates)
                loss.backward()
                total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        if not math.isfinite(total):
            raise FloatingPointError('Nonfinite V7 training loss')
        return total, semantic_scale
    finally:
        model.decoder_mode = old_mode


def stage_train(model, classifier, data, cfg, args, stage, baseline, fingerprint, stop_after_updates=None):
    folder = Path(cfg.root)/'transceiver'/stage['name']
    folder.mkdir(parents=True, exist_ok=True)
    last, best, done = folder/'last.pt', folder/'best.pt', folder/'complete.json'
    spec = dict(fingerprint=fingerprint, stage=stage)
    configure_trainable(model, stage['kind'])
    groups = []
    for new in (False, True):
        parameters = [p for name, p in model.named_parameters() if p.requires_grad and name.startswith('refiner.') == new]
        if parameters:
            groups.append(dict(params=parameters, lr=stage['new_lr'] if new else stage['base_lr']))
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-6, foreach=True)
    schedule = GroupCosine(optimizer, stage['epochs'])
    ema = core.EMA(model, .99)
    epoch = cursor = step = 0
    total_loss = 0.
    # The retained input is a real candidate, so a poor stage cannot force regression.
    initial_modes = ('quality', 'fast', 'balanced') if stage['kind'] == 'exits' else ('quality',)
    initial_frame = panel(model, classifier, data, cfg, initial_modes)
    best_score = panel_metrics(initial_frame)['score']
    if stage['kind'] == 'exits':
        initial_exits = initial_frame[initial_frame.decoder_mode != 'quality']
        best_score += .1*float(initial_exits.mean_image_psnr_db.mean()+20*initial_exits.accuracy.mean())
    if not core.checkpoint_exists(best):
        core.atomic_save(dict(spec=spec, model=core.cpu_state(model), metrics=panel_metrics(initial_frame), epoch=0), best)
        initial_frame.to_csv(folder/'best_validation.csv', index=False)
    if core.checkpoint_exists(last):
        state = core.safe_load(last)
        if state['spec'] != spec:
            raise ValueError('Training settings changed; use a new --run-name')
        model.load_state_dict(state['model'])
        ema.model.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        epoch, cursor, step = state['epoch'], state['cursor'], state['step']
        total_loss, best_score = state['total_loss'], state['best_score']
        core.restore_rng(state['rng'])
        print('V7_RESUME', stage['name'], 'completed_epochs', epoch, 'cursor', cursor, flush=True)
    if done.exists():
        completed = core.safe_load(best)
        if completed['spec'] != spec:
            raise ValueError('Completed stage settings changed')
        model.load_state_dict(completed['model'])
        return completed['metrics']
    ds = core.training_plain_data(data)
    saved = time.monotonic()
    updates = 0

    def save():
        core.atomic_save(dict(spec=spec, model=core.cpu_state(model), ema=core.cpu_state(ema.model),
            optimizer=optimizer.state_dict(), schedule=schedule.state_dict(), epoch=epoch, cursor=cursor,
            step=step, total_loss=total_loss, best_score=best_score, rng=core.rng_state()), last)
        print('V7_CHECKPOINT', str(last), 'completed_epochs', epoch, 'cursor', cursor, flush=True)

    while epoch < stage['epochs']:
        tick = time.monotonic()
        for x, y in core.epoch_loader(ds, cfg, epoch, cursor):
            loss, coefficient = update(model, ema, optimizer, x, y, classifier, cfg, args, stage, step)
            total_loss += loss*len(x)
            cursor += len(x)
            step += 1
            updates += 1
            if step % 20 == 0:
                print('V7_PROGRESS', stage['name'], epoch+1, cursor, '/', len(ds), 'loss', loss,
                      'semantic_coefficient', coefficient, flush=True)
            if core.STOP_REQUESTED or time.monotonic()-saved >= args.checkpoint_minutes*60:
                save()
                saved = time.monotonic()
                if core.STOP_REQUESTED:
                    raise KeyboardInterrupt('Saved at a completed optimizer update')
            if stop_after_updates is not None and updates >= stop_after_updates:
                save()
                raise InterruptedError('Deliberate resume test')
        training_seconds = time.monotonic()-tick
        if epoch == 0 or (epoch+1) % args.validation_every == 0 or epoch+1 == stage['epochs']:
            modes = ('quality', 'fast', 'balanced') if stage['kind'] == 'exits' else ('quality',)
            for source, candidate in (('raw', model), ('ema', ema.model)):
                frame = panel(candidate, classifier, data, cfg, modes)
                passed, guard = validation_guard(baseline, frame, args.psnr_loss_budget)
                metrics = panel_metrics(frame)
                score = metrics['score']
                if stage['kind'] == 'exits':
                    exits = frame[frame.decoder_mode != 'quality']
                    score += .1*float(exits.mean_image_psnr_db.mean()+20*exits.accuracy.mean())
                    # Quality must remain exactly identical to this stage's input.
                    q = frame[frame.decoder_mode == 'quality'].reset_index(drop=True)
                    initial_q = initial_frame[initial_frame.decoder_mode == 'quality'].reset_index(drop=True)
                    passed = passed and np.allclose(q[['mean_image_psnr_db', 'accuracy']],
                                                    initial_q[['mean_image_psnr_db', 'accuracy']], atol=1e-6, rtol=0)
                if passed and score > best_score+1e-6:
                    best_score = score
                    core.atomic_save(dict(spec=spec, model=core.cpu_state(candidate), metrics=metrics,
                                           epoch=epoch+1, source=source), best)
                    frame.to_csv(folder/'best_validation.csv', index=False)
                frame.to_csv(folder/f'validation_{epoch+1:04d}_{source}.csv', index=False)
                print('V7_VALIDATION', json.dumps(dict(stage=stage['name'], epoch=epoch+1, source=source,
                    accepted_by_guard=passed, best_score=best_score, **metrics, **guard)), flush=True)
        epoch += 1
        cursor = 0
        schedule.step(epoch)
        print('V7_EPOCH', json.dumps(dict(stage=stage['name'], completed_epochs=epoch, loss=total_loss/len(ds),
            training_seconds=training_seconds, learning_rates=[g['lr'] for g in optimizer.param_groups])), flush=True)
        total_loss = 0.
        save()
        if core.STOP_REQUESTED:
            raise KeyboardInterrupt('Saved after epoch')
    completed = core.safe_load(best)
    model.load_state_dict(completed['model'])
    write_json(dict(spec=spec, completed_epochs=epoch, best_epoch=completed['epoch'],
                          best_metrics=completed['metrics']), done)
    return completed['metrics']
