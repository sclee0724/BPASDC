"""Task-priority parameter gradients, paired validation, and resumable repair.

Projection is on PARAMETER gradients, not image gradients. It is a local
first-order construction; it is not a finite-step accuracy guarantee. Deployment
selection therefore also requires actual paired accuracy/PSNR non-regression.
"""
import copy
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from v76_io import bootstrap_legacy, write, read
bootstrap_legacy()
import bpasdc_v6_engine as core
from v73_losses import paired_augmentation, visible_image, training_rates
from v73_validation import stable_evaluation
from v76_model import configure
from v76_optimizer import assign_gradients,normalize_optimizer_state


def task_priority_gradients(pixel, task, parameters, ratio=1.):
    """Remove only the conflicting distortion component; retain the task gradient.

    Given r=grad(pixel), s=grad(task), use r' = r-min(r.s,0)*s/||s||²
    and g=r'+ratio*||r||*s/||s||. Thus g.s >= 0, up to rounding.
    Frozen/unused tensors are treated as zero without dense vector flattening.
    """
    parameters = list(parameters)
    r = torch.autograd.grad(pixel, parameters, retain_graph=True, allow_unused=True)
    s = torch.autograd.grad(task, parameters, allow_unused=True)
    return project_vectors(r,s,ratio,pixel)


def project_vectors(r,s,ratio,reference):
    zero = reference.new_zeros((), dtype=torch.float32)
    rr = sum((g.float().square().sum() for g in r if g is not None), zero)
    ss = sum((g.float().square().sum() for g in s if g is not None), zero)
    dot = sum(((a.float() * b.float()).sum() for a, b in zip(r, s)
               if a is not None and b is not None), zero)
    projection = dot.clamp(max=0) / ss.clamp_min(1e-30)
    scale = ratio * torch.sqrt(rr / ss.clamp_min(1e-30))
    scale = torch.where(ss > 1e-30, scale, zero)
    result = []
    for a, b in zip(r, s):
        if a is None and b is None:
            result.append(None)
        elif b is None:
            result.append(a.detach())
        else:
            base = torch.zeros_like(b) if a is None else a
            result.append((base + (scale - projection) * b).detach())
    return result, dict(conflict=dot < 0, cosine=dot / torch.sqrt(rr * ss).clamp_min(1e-30),
        task_direction_dot=(dot - projection * ss + scale * ss).detach(),
        distortion_norm=rr.sqrt().detach(), task_norm=ss.sqrt().detach())


def semantic_loss(classifier, image, labels, source_logits, clean_logits):
    # Same frozen FP32 evaluator and TTA as measurement. No evaluator training.
    with torch.autocast(image.device.type, enabled=False):
        logits = classifier(visible_image(image.float()))
        ce = F.cross_entropy(logits, labels, reduction='none')
        source_ce = F.cross_entropy(source_logits, labels, reduction='none')
        def kl(target):
            return F.kl_div(F.log_softmax(logits / 2, 1),
                F.softmax(target / 2, 1), reduction='batchmean') * 4
        loss = ce.mean() + kl(source_logits) + .25 * kl(clean_logits)
        loss = loss + .5 * F.relu(ce - source_ce).mean()
    return loss


def update(model, teacher, classifier, ema, optimizer, x, y, cfg, args, recipe, step):
    model.train()
    teacher.eval()
    classifier.eval()
    optimizer.zero_grad(set_to_none=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    rates = training_rates(step, args.rates_per_step)
    # Alternate maximum/narrow subnets; over six steps all width/rate combinations
    # occur. Every branch uses the same source image and physical-channel draw.
    modes = ('quality', ('slim', 'balanced')[step % 2])
    sums = dict(pixel=torch.zeros((),device=core.DEVICE), task=torch.zeros((),device=core.DEVICE))
    pixel_gradients = [None]*len(parameters)
    task_gradients = [None]*len(parameters)
    adapter_only = all(not p.requires_grad or name.startswith('semantic_refine.')
                       for name,p in model.named_parameters())
    adapter_only = adapter_only and model.encoder_matches_teacher
    encoder_trainable = any(p.requires_grad and name.startswith(('encoder_','latent_head.'))
                            for name,p in model.named_parameters())
    for lo in range(0, len(x), cfg.batch):
        xi = paired_augmentation(x[lo:lo + cfg.batch].to(core.DEVICE), args.crop_padding)
        yi = y[lo:lo + cfg.batch].to(core.DEVICE)
        snr = torch.rand(len(xi), device=xi.device) * 20
        control = torch.where(torch.rand_like(snr) < .5, 15., 20.)
        snr = torch.where(torch.rand_like(snr) < .6, control, snr)
        noise = torch.randn(len(xi), 32 * 48, 2, device=xi.device)
        fading = torch.randn(len(xi), 1, 2, device=xi.device) / math.sqrt(2)
        pn = torch.randn(len(xi), cfg.pilot_symbols, 2, device=xi.device)
        with torch.no_grad(), torch.autocast(core.DEVICE.type, enabled=False):
            clean_logits = classifier(xi.float()).detach()
        with torch.no_grad(),core.v5_amp(cfg):
            shared_features = model.features(xi,snr)
        for c in rates:
            # The shared RGB stem is protected in all stages. The joint pilot
            # can update the sliced encoder at a much smaller learning rate.
            with torch.set_grad_enabled(encoder_trainable),core.v5_amp(cfg):
                latent = model.encode(shared_features,c,snr)
                if model.receiver=='pilot_mmse':
                    received,receiver_snr,_ = core.receive_with_pilots(latent,snr,cfg.train_channel,
                        cfg.pilot_symbols,noise[:,:32*c],fading,pn)
                else:
                    received = core.wireless_channel(latent,snr,cfg.train_channel,noise[:,:32*c],fading)
                    receiver_snr = snr
            # Teacher always uses ITS original payload. In the joint stage it
            # must not decode the student's changed code and call it a source
            # reference. The two physical channels share only noise/pilot draws.
            with torch.no_grad(),core.v5_amp(cfg):
                teacher_latent = teacher.encode(shared_features,c,snr)
                if teacher.receiver=='pilot_mmse':
                    teacher_received,teacher_snr,_ = core.receive_with_pilots(teacher_latent,snr,cfg.train_channel,
                        cfg.pilot_symbols,noise[:,:32*c],fading,pn)
                else:
                    teacher_received = core.wireless_channel(teacher_latent,snr,cfg.train_channel,noise[:,:32*c],fading)
                    teacher_snr = snr
            for mode_index,mode in enumerate(modes):
                with teacher.budget(mode), torch.no_grad(), core.v5_amp(cfg):
                    target = teacher.decode(teacher_received,c,teacher_snr).detach()
                with torch.no_grad(), torch.autocast(core.DEVICE.type, enabled=False):
                    source_logits = classifier(target.float().clamp(0, 1)).detach()
                with model.budget(mode), core.v5_amp(cfg):
                    image = (target+model.semantic_refine(received,target,c,receiver_snr,mode)) if adapter_only else (
                        model.decode(received,c,receiver_snr))
                    image = image.float()
                    visible = visible_image(image)
                    mse = (visible - xi).square().flatten(1).mean(1)
                    # MSE has a modest per-image log component; semantic direction
                    # is protected before any relative gradient weighting.
                    pixel = .8 * mse.mean() + .2 * mse.detach().mean() * mse.clamp_min(1e-8).log().mean()
                    pixel = pixel + .05 * F.mse_loss(visible, target.float())
                task = semantic_loss(classifier, image, yi, source_logits, clean_logits)
                fraction = len(xi) / len(x) / len(rates) / len(modes)
                rg = torch.autograd.grad(pixel,parameters,retain_graph=True,allow_unused=True)
                sg = torch.autograd.grad(task,parameters,allow_unused=True,
                    retain_graph=encoder_trainable and mode_index<len(modes)-1)
                for accumulator,values in ((pixel_gradients,rg),(task_gradients,sg)):
                    for i,g in enumerate(values):
                        if g is not None:
                            if accumulator[i] is None:
                                accumulator[i] = g.detach().mul(fraction)
                            else:
                                accumulator[i].add_(g.detach(),alpha=fraction)
                sums['pixel'] += pixel.detach()*fraction
                sums['task'] += task.detach()*fraction
    # Protect the aggregate effective-batch task objective across all sampled
    # rates AND widths, rather than projecting separately and then summing
    # possibly conflicting per-subnet directions.
    gradients,stat = project_vectors(pixel_gradients,task_gradients,recipe['task_ratio'],sums['pixel'])
    aligned = assign_gradients(parameters,gradients)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step()
    ema.update(model)
    model.decoder_mode = 'quality'
    tensors = [sums['pixel'],sums['task'],stat['cosine'],stat['conflict'].float(),
               stat['task_direction_dot'],norm]
    values = torch.stack(tensors).detach().cpu().tolist()
    return dict(zip(('pixel','task','cosine','conflict','task_direction_dot','gradient_norm'),values),
        rates=rates,modes=list(modes),
        projection_scope='aggregate effective batch across microbatches, rates, and widths',
        shared_stem_reused=True,teacher_uses_own_physical_payload=True,
        optimizer_backend='AdamW foreach; fused=False',gradient_layouts_aligned=aligned,
        encoder_trainable=encoder_trainable)


@torch.no_grad()
def observe(model, classifier, ds, cfg, indices, repeats=1):
    from torch.utils.data import Subset
    model.eval()
    classifier.eval()
    pairs = [(c, s) for c in (6, 12, 16, 24, 48) for s in (15., 20.)]
    pairs += [(6, 0.), (16, 0.), (6, 10.), (16, 10.)]
    if cfg.profile == 'debug':
        pairs = [(12, 15.), (48, 20.)]
    rows = []
    batches = [(x.to(core.DEVICE), y.to(core.DEVICE)) for x, y in
               core.loader(Subset(ds, list(indices)), cfg, batch=cfg.batch)]
    with stable_evaluation():
        for mode in ('slim', 'balanced', 'quality'):
            with model.budget(mode):
                for c, snr in pairs:
                    for repeat in range(repeats):
                        offset = 0
                        for batch, (x, y) in enumerate(batches):
                            seed = 760000 + 100000 * repeat + 1000 * c + int(snr*10) + batch*17
                            image = core.v5_inference(model, x, c, snr, cfg.train_channel, cfg, seed)
                            correct = (classifier(image.float()).argmax(1) == y).float().cpu().tolist()
                            psnr = core.psnr_each(x, image).cpu().tolist()
                            rows.extend(dict(image_id=int(indices[offset+j]), mode=mode, c=c,
                                snr_db=snr, repeat=repeat, psnr_db=p, accuracy=a)
                                for j, (p, a) in enumerate(zip(psnr, correct)))
                            offset += len(x)
    import pandas as pd
    return pd.DataFrame(rows)


def evidence(source, candidate):
    keys = ['image_id', 'mode', 'c', 'snr_db', 'repeat']
    a = source.set_index(keys).sort_index()
    b = candidate.set_index(keys).sort_index()
    if not a.index.equals(b.index) or a.index.has_duplicates:
        raise ValueError('Validation image/rate/noise pairing changed')
    delta = b[['psnr_db', 'accuracy']] - a[['psnr_db', 'accuracy']]
    points = delta.groupby(level=['mode', 'c', 'snr_db']).mean()
    focus = delta[delta.index.get_level_values('c') <= 24]
    control = focus[focus.index.get_level_values('snr_db') >= 15]
    seeds = points[points.index.get_level_values('c') == 48]
    # Check each width as well as the average: a max-width gain cannot conceal
    # another narrow subnet's semantic collapse.
    widths = focus.groupby(level='mode').mean()
    guard = bool(widths.accuracy.min() >= -.002 and widths.psnr_db.min() >= -.10
        and points.accuracy.min() >= -.02 and points.psnr_db.min() >= -.30
        and seeds.accuracy.min() >= -.005)
    p, acc = float(focus.psnr_db.mean()), float(focus.accuracy.mean()) * 100
    control_acc = float(control.accuracy.mean()) * 100
    gain = bool((p >= .10 and acc >= 0) or (control_acc >= .50 and p >= -.05))
    return dict(guard=guard, practical_gain=guard and gain,
        score=float(candidate.psnr_db.mean() + 40*candidate.accuracy.mean()),
        psnr_gain_db=p, accuracy_gain_pp=acc, control_accuracy_gain_pp=control_acc,
        worst_point_accuracy_gain_pp=float(points.accuracy.min())*100,
        width_mean_changes=widths.reset_index().to_dict('records'),
        scope='paired development non-regression gate, not a statistical safety certificate')


def make_optimizer(model, recipe, scope):
    info = configure(model, scope)
    groups = []
    for category,factor in (('new',1.),('decoder',.15),('encoder',.03)):
        def group_for(name):
            if name.startswith('semantic_refine.'):
                return 'new'
            return 'encoder' if name.startswith(('encoder_','latent_head.')) else 'decoder'
        parameters = [p for name,p in model.named_parameters() if p.requires_grad and group_for(name)==category]
        if parameters:
            groups.append(dict(params=parameters, lr=recipe['lr']*factor))
    info['optimizer_backend'] = 'AdamW foreach; fused=False'
    return torch.optim.AdamW(groups,weight_decay=1e-5,fused=False,foreach=True),info


def train_stage(model, teacher, classifier, data, cfg, args, recipe, scope,
                baseline, tune_indices, folder, fingerprint, horizon, target, stop_after=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(fingerprint=fingerprint, recipe=recipe, scope=scope, horizon=horizon)
    optimizer, trainable = make_optimizer(model, recipe, scope)
    ema = core.EMA(model, args.ema_decay)
    epoch = cursor = step = call_steps = stale = 0
    history = []
    best_score = -1e30
    lrs = [g['lr'] for g in optimizer.param_groups]
    if core.checkpoint_exists(folder/'last.pt'):
        saved = core.safe_load(folder/'last.pt')
        if saved['spec'] != spec:
            raise ValueError('Training recipe changed; choose a new run directory')
        model.load_state_dict(saved['model'])
        ema.model.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        normalize_optimizer_state(optimizer)
        epoch, cursor, step, stale = [saved[k] for k in ('epoch','cursor','step','stale')]
        history, best_score = saved['history'], saved['best_score']
        core.restore_rng(saved['rng'])
        print('V76_RESUME', folder.name, epoch, cursor, flush=True)
    ds = core.training_plain_data(data)
    per_epoch = math.ceil(len(ds) / cfg.effective_batch)
    saved_at = time.monotonic()
    def save():
        core.atomic_save(dict(spec=spec, model=core.cpu_state(model), ema=core.cpu_state(ema.model),
            optimizer=optimizer.state_dict(), epoch=epoch, cursor=cursor, step=step, stale=stale,
            history=history, best_score=best_score, rng=core.rng_state()), folder/'last.pt')
        print('V76_CHECKPOINT', str(folder/'last.pt'), 'epoch', epoch, 'cursor', cursor, flush=True)
    while epoch < target:
        if epoch >= args.minimum_epochs and stale >= args.patience_checks:
            break
        started = time.monotonic()
        initial_cursor = cursor
        for x, y in core.epoch_loader(ds, cfg, epoch, cursor):
            progress = step / max(1, per_epoch)
            warm = min(2., horizon/4)
            factor = .25 + .75*progress/max(warm, 1e-8) if progress < warm else (
                .1 + .9*.5*(1+math.cos(math.pi*min(1.,(progress-warm)/max(1.,horizon-warm)))))
            for group, lr in zip(optimizer.param_groups, lrs):
                group['lr'] = lr * factor
            stats = update(model, teacher, classifier, ema, optimizer, x, y, cfg, args, recipe, step)
            cursor += len(x)
            step += 1
            call_steps += 1
            if step % args.log_every == 0 or cursor >= len(ds):
                print('V76_TRAIN', json.dumps(dict(stage=folder.name, epoch=epoch+1,
                    images=cursor, **stats)), flush=True)
            if stop_after is not None and call_steps >= stop_after:
                save()
                raise InterruptedError('Deliberate checkpoint/resume test')
            if core.STOP_REQUESTED or time.monotonic()-saved_at >= 60*args.checkpoint_minutes:
                save()
                saved_at = time.monotonic()
                if core.STOP_REQUESTED:
                    raise KeyboardInterrupt('Completed optimizer update saved')
        training_seconds = time.monotonic()-started
        validation_started = time.monotonic()
        should_check = epoch == 0 or (epoch+1) % args.validation_every == 0 or epoch+1 == target
        if should_check:
            improved = False
            for label, net in (('raw', model), ('ema', ema.model)):
                observed = observe(net, classifier, data['val'], cfg, tune_indices, args.validation_repeats)
                report = evidence(baseline, observed)
                row = dict(epoch=epoch+1, state=label, **report)
                history.append(row)
                observed.to_csv(folder/f'validation_{epoch+1:04d}_{label}.csv', index=False)
                # A small scalar-score increase cannot outweigh an accuracy collapse.
                if report['guard'] and report['score'] > best_score:
                    best_score = report['score']
                    core.atomic_save(dict(model=core.cpu_state(net), report=row), folder/'best.pt')
                    improved = True
                print('V76_VALIDATION', json.dumps(dict(stage=folder.name, **row)), flush=True)
            stale = 0 if improved else stale+1
        epoch += 1
        cursor = 0
        print('V76_EPOCH', json.dumps(dict(stage=folder.name, completed=epoch,
            target=target, horizon=horizon, training_seconds=training_seconds,
            validation_seconds=time.monotonic()-validation_started,
            source_images_per_second=(len(ds)-initial_cursor)/max(training_seconds,1e-9),
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if core.DEVICE.type=='cuda' else 0.)), flush=True)
        save()
        saved_at = time.monotonic()
    accepted_candidate = core.checkpoint_exists(folder/'best.pt')
    selected = core.safe_load(folder/'best.pt') if accepted_candidate else None
    if selected:
        model.load_state_dict(selected['model'])
    report = dict(spec=spec, completed_epochs=epoch, candidate_available=accepted_candidate,
        best=selected['report'] if selected else None, trainable=trainable, history=history)
    write(report, folder/'report.json')
    return report


def training(model, teacher, classifier, data, cfg, args, splits, fingerprint):
    root = Path(cfg.root)/'transceiver'
    root.mkdir(parents=True, exist_ok=True)
    source = core.cpu_state(model)
    tune = splits['tune'][:args.validation_images]
    baseline = observe(teacher, classifier, data['val'], cfg, tune, args.validation_repeats)
    baseline.to_csv(root/'source_tune.csv', index=False)
    recipes = [dict(name='retain_adapter',scope='adapter',lr=args.adapter_lr,task_ratio=1.),
               dict(name='retain_decoder',scope='decoder',lr=args.adapter_lr*.5,task_ratio=2.),
               dict(name='retain_joint',scope='joint',lr=args.adapter_lr*.5,task_ratio=2.)]
    pilot_path = root/'pilot_selection.json'
    if pilot_path.exists():
        locked = read(pilot_path)
        if locked['fingerprint'] != fingerprint:
            raise ValueError('Pilot selection settings changed')
        candidates = [(r['score'],r['recipe']) for r in locked['candidates']]
    else:
        candidates = []
        for recipe in recipes:
            model.load_state_dict(source)
            model.encoder_matches_teacher = True
            core.seed_all(args.seed+760)
            report = train_stage(model, teacher, classifier, data, cfg, args, recipe, recipe['scope'],
                baseline, tune, root/recipe['name'], fingerprint,
                args.pilot_epochs+args.continue_epochs, args.pilot_epochs)
            if report['candidate_available'] and report['best']['practical_gain']:
                candidates.append((report['best']['score'], recipe))
        write(dict(fingerprint=fingerprint,candidates=[dict(score=s, recipe=r) for s,r in candidates],
            rule='continue only a measured semantic-preserving practical gain'), pilot_path)
    selected_report = dict(improved=False, selected='source', reason='no pilot with semantic-preserving practical gain')
    model.load_state_dict(source)
    model.encoder_matches_teacher = True
    if candidates:
        _, recipe = max(candidates, key=lambda row: row[0])
        train_stage(model, teacher, classifier, data, cfg, args, recipe, recipe['scope'], baseline,
            tune, root/recipe['name'], fingerprint, args.pilot_epochs+args.continue_epochs,
            args.pilot_epochs+args.continue_epochs)
        best_tune = observe(model, classifier, data['val'], cfg, tune, args.validation_repeats)
        if evidence(baseline, best_tune)['practical_gain']:
            adapted = core.cpu_state(model)
            # A lower-LR decoder polish follows the winning pilot. It protects
            # that candidate's encoder, which may already have improved jointly.
            if args.polish_epochs:
                polish = dict(name='decoder_polish', lr=args.adapter_lr*.25, task_ratio=2.)
                train_stage(model, teacher, classifier, data, cfg, args, polish, 'decoder', baseline,
                    tune, root/'decoder_polish', fingerprint, args.polish_epochs, args.polish_epochs)
                if not evidence(baseline, observe(model, classifier, data['val'], cfg,
                        tune, args.validation_repeats))['practical_gain']:
                    model.load_state_dict(adapted)
            # Confirmation happens once, after all tuning choices have been locked.
            before = observe(teacher, classifier, data['val'], cfg, splits['confirm'], args.confirm_repeats)
            after = observe(model, classifier, data['val'], cfg, splits['confirm'], args.confirm_repeats)
            before.to_csv(root/'source_confirm.csv', index=False)
            after.to_csv(root/'candidate_confirm.csv', index=False)
            confirmed = evidence(before, after)
            if confirmed['practical_gain']:
                selected_report = dict(improved=True, selected=recipe['name'], confirmation=confirmed)
            else:
                selected_report = dict(improved=False, selected='source',
                    reason='candidate failed paired confirmation; source explicitly restored', confirmation=confirmed)
                model.load_state_dict(source)
        else:
            model.load_state_dict(source)
    # A rejected new branch must not add inference work to the source fallback.
    # Save this functional flag atomically alongside weights and selection.
    model.semantic_enabled = bool(selected_report['improved'])
    selected_report.update(selected_model_digest=core.model_digest(model),
        functional_spec=dict(semantic_refinement_enabled=model.semantic_enabled),
        source_fallback=not selected_report['improved'], classifier_unchanged=True,
        performance_gain_is_measured_not_promised=True)
    # Embed selection metadata in the atomic checkpoint so a power loss between
    # checkpoint replacement and JSON replacement remains recoverable.
    core.atomic_save(dict(model=core.cpu_state(model), fingerprint=fingerprint,
        digest=core.model_digest(model),selection=selected_report,
        functional_spec=selected_report['functional_spec']), root/'selected.pt')
    write(selected_report, root/'selection.json')
    print('V76_SELECTION', json.dumps(selected_report), flush=True)
    return selected_report
