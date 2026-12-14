"""Matched per-image validation; tuning and confirmation are disjoint."""
from contextlib import contextmanager
import math
import statistics as st
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset
import bpasdc_v6_engine as core
from v73_model import MODES


@contextmanager
def stable_evaluation():
    before = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
              torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    rng = core.rng_state()
    try:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
         torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) = before
        core.restore_rng(rng)


def partitions(data, images):
    n = len(data['val'])
    half = n // 2
    size = min(images, half)
    if size < 2:
        raise ValueError('At least four original neural-validation images are required')
    return dict(tune=list(range(size)), confirm=list(range(half, half + size)),
                parent_split='original neural validation only; neither BO partitions nor canonical test')


def grid(cfg):
    if cfg.profile == 'debug':
        return [(12, 15.), (48, 15.)]
    return [(c, s) for c in (6, 8, 12, 16, 24, 48) for s in (0., 10., 15., 20.)]


@torch.no_grad()
def observations(model, classifier, data, cfg, indices, repeats=2):
    model.eval()
    classifier.eval()
    model.decoder_mode = 'quality'
    # Cache validation tensors once; no image augmentation or train transforms.
    key = tuple(indices)
    cache = getattr(cfg, '_v73_validation_cache', {})
    if key not in cache:
        batches = list(core.loader(Subset(data['val'], indices), cfg, batch=cfg.batch))
        cache[key] = [(x.to(core.DEVICE), y.to(core.DEVICE)) for x, y in batches]
        cfg._v73_validation_cache = cache
    rows = []
    with stable_evaluation():
        for mode in MODES:
            with model.budget(mode):
                for c, snr in grid(cfg):
                    for repeat in range(repeats):
                        offset = 0
                        for batch, (x, y) in enumerate(cache[key]):
                            seed = cfg.seed + 100000 * repeat + 1000 * c + int(snr * 10) + batch * 17
                            rec = core.v5_inference(model, x, c, snr, cfg.train_channel, cfg, seed)
                            with torch.autocast(core.DEVICE.type, enabled=False):
                                correct = (classifier(rec.float()).argmax(1) == y).float().cpu().tolist()
                            psnr = core.psnr_each(x, rec).cpu().tolist()
                            for j, (p, a) in enumerate(zip(psnr, correct)):
                                rows.append(dict(image_id=indices[offset + j], decoder_mode=mode, c=c,
                                    snr_db=snr, repeat=repeat, psnr_db=p, correct=a))
                            offset += len(x)
    return pd.DataFrame(rows)


def frame(obs, cfg):
    rows = []
    for (mode, c, snr), values in obs.groupby(['decoder_mode', 'c', 'snr_db'], sort=True):
        rows.append(dict(channel=cfg.train_channel, decoder_mode=mode, c=int(c), snr_db=float(snr),
            mean_image_psnr_db=float(values.psnr_db.mean()), accuracy=float(values.correct.mean()),
            images=int(values.image_id.nunique()), channel_draws=int(values['repeat'].nunique())))
    return pd.DataFrame(rows)


def metrics(obs):
    # Equal weight per (image, rate, SNR); repeats are not new independent images.
    focus = obs[obs.c <= 24]
    return dict(mean_psnr_db=float(focus.psnr_db.mean()), mean_accuracy=float(focus.correct.mean()),
                score=float(focus.psnr_db.mean() + 20 * focus.correct.mean()),
                largest_psnr_db=float(focus[focus.decoder_mode == 'quality'].psnr_db.mean()),
                largest_accuracy=float(focus[focus.decoder_mode == 'quality'].correct.mean()))


def paired_evidence(baseline, candidate, args):
    keys = ['image_id', 'decoder_mode', 'c', 'snr_db', 'repeat']
    if baseline.duplicated(keys).any() or candidate.duplicated(keys).any():
        raise ValueError('Duplicate per-image observations')
    a = baseline.set_index(keys).sort_index()
    b = candidate.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        raise ValueError('Validation image/rate/SNR/noise pairing changed')
    d = b[['psnr_db', 'correct']] - a[['psnr_db', 'correct']]
    point = d.groupby(level=['decoder_mode', 'c', 'snr_db']).mean()
    low = d[d.index.get_level_values('c') <= 24]
    control = low[low.index.get_level_values('snr_db') >= 15]
    by_image = low.groupby(level='image_id').mean()
    n = len(by_image)
    psnr_gain = float(low.psnr_db.mean())
    accuracy_gain = float(low.correct.mean()) * 100
    control_gain = float(control.correct.mean()) * 100
    psnr_sem = float(by_image.psnr_db.std(ddof=1) / math.sqrt(n))
    accuracy_sem = float(by_image.correct.std(ddof=1) / math.sqrt(n)) * 100
    quality = d[d.index.get_level_values('decoder_mode') == 'quality']
    quality_points = point.loc['quality']
    seed = quality_points.loc[48] if 48 in quality_points.index.get_level_values('c') else point.iloc[:0]
    worst_psnr = float(point.psnr_db.min())
    worst_accuracy = float(point.correct.min())
    seed_accuracy = float(seed.correct.min()) if len(seed) else 0.
    guard = (float(quality_points.psnr_db.min()) >= -args.psnr_loss_budget
             and float(quality.correct.mean()) >= -.002 and float(d.correct.mean()) >= -.002
             and worst_psnr >= -.5 and worst_accuracy >= -.02 and seed_accuracy >= -.005)
    def gain(subset):
        subset = subset[subset.index.get_level_values('c') <= 24]
        controls = subset[subset.index.get_level_values('snr_db') >= 15]
        p, a = float(subset.psnr_db.mean()), 100 * float(subset.correct.mean())
        ac = 100 * float(controls.correct.mean())
        return ((p >= args.min_psnr_gain_db and a >= 0.)
                or (ac >= args.min_accuracy_gain_pp and p >= -.03))
    quality_gain = gain(quality)
    narrow = d[d.index.get_level_values('decoder_mode') != 'quality']
    narrow_gain = gain(narrow)
    genuine_gain = quality_gain or narrow_gain
    score_gain = psnr_gain + .2 * accuracy_gain
    passed = bool(guard and genuine_gain and score_gain > 0.)
    evidence = dict(passed=passed, guard_passed=bool(guard), low_rate_psnr_gain_db=psnr_gain,
        largest_quality_gain=bool(guard and quality_gain), narrow_width_gain=bool(guard and narrow_gain),
        largest_worst_psnr_change_db=float(quality_points.psnr_db.min()),
        low_rate_accuracy_gain_pp=accuracy_gain, control_accuracy_gain_pp=control_gain,
        score_gain=score_gain, worst_point_psnr_change_db=worst_psnr,
        worst_point_accuracy_change_pp=100 * worst_accuracy, seed_accuracy_change_pp=100 * seed_accuracy,
        unique_paired_images=n, paired_image_psnr_sem_db=psnr_sem,
        paired_image_accuracy_sem_pp=accuracy_sem,
        approximate95_psnr_gain_interval_db=[psnr_gain - 1.96 * psnr_sem, psnr_gain + 1.96 * psnr_sem],
        approximate95_accuracy_gain_interval_pp=[accuracy_gain - 1.96 * accuracy_sem, accuracy_gain + 1.96 * accuracy_sem],
        gate='declared practical validation gains and regression guard; not a statistical safety certificate',
        canonical_test_used=False)
    return passed, evidence
