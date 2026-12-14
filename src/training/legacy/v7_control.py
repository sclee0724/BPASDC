"""Frozen-model BO on rotating image panels plus independent validation."""
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset
import bpasdc_v6_engine as core
from v7_io import write_json
from v6_control import JointAction, JointBOConfig
from v7_gp import ImageAwareEpisode, combine_images, independent_certificate


def compact(measurement):
    return {key: value for key, value in measurement.items() if key != 'image_statistics'}


def render_progress(episode, folder, chosen):
    rows = episode.rows
    fig, axes = core.plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    if rows:
        rounds = [r['round'] for r in rows]
        for axis, metric, threshold in zip(axes[:3], ('psnr_db', 'accuracy', 'latency_ms'), episode.config.thresholds):
            axis.plot(rounds, [r[metric] for r in rows], marker='.', label='actual query measurement')
            axis.axhline(threshold, color='tab:red', linestyle='--', label='fixed threshold')
            axis.set_ylabel(metric)
            axis.legend(fontsize=8)
        axes[3].step(rounds, [r['payload_rate'] for r in rows], where='post', label='actual queried payload rate')
        if chosen is not None:
            c = int(chosen.split('_')[0][1:])
            axes[3].scatter([rounds[-1]], [c/96.], marker='*', s=110, color='tab:green',
                            label='post-search independently validated recommendation')
        axes[3].set_ylabel('payload c/96')
        axes[3].legend(fontsize=8)
        axes[4].step(rounds, [r['safe_count_after'] for r in rows], where='post')
        axes[4].set_ylabel('GP safe set size')
    else:
        for axis in axes:
            axis.text(.5, .5, episode.state['status'], ha='center', transform=axis.transAxes)
    for axis in axes:
        axis.grid(alpha=.2)
    axes[-1].set_xlabel('Actual online query round')
    fig.suptitle('Measured image-aware BO | '+episode.state['status'])
    fig.tight_layout()
    fig.savefig(folder/'control_progress.png', dpi=150)
    core.plt.close(fig)


class RotatingMeasurement:
    def __init__(self, model, classifier, ds, indices, cfg, args, snr, mode, split, panel_size=None):
        self.model, self.classifier, self.cfg, self.args = model, classifier, cfg, args
        self.snr, self.mode, self.split = float(snr), mode, split
        self.indices = list(map(int, indices))
        if len(self.indices) < 2 or len(set(self.indices)) != len(self.indices):
            raise ValueError('A measurement pool requires distinct images')
        self.size = min(panel_size or args.controller_batch, len(self.indices))
        self.cohort = hashlib.sha256(json.dumps(dict(split=split, indices=self.indices)).encode()).hexdigest()
        self.x, self.y = next(iter(core.loader(Subset(ds, self.indices), cfg, batch=len(self.indices))))
        self.x, self.y = self.x.to(core.DEVICE), self.y.to(core.DEVICE)

    def context(self):
        return dict(channel=self.cfg.train_channel, snr_db=self.snr, source_cohort=self.cohort,
                    split=self.split, latency_scope=self.args.bo_latency_scope,
                    model_digest=core.model_digest(self.model), classifier=core.evaluator_signature(self.classifier),
                    pool_images=len(self.indices), panel_images=self.size)

    @torch.inference_mode()
    def __call__(self, action, seed):
        c_text, mode = str(action).split('_', 1)
        c = int(c_text[1:])
        if mode != self.mode or c not in core.CS:
            raise ValueError('Action outside declared receiver mode/rate domain')
        ids = np.random.default_rng(seed).choice(len(self.indices), self.size, replace=False)
        order = torch.as_tensor(ids, device=core.DEVICE)
        x, y = self.x.index_select(0, order), self.y.index_select(0, order)
        old = self.model.decoder_mode
        self.model.decoder_mode = mode
        try:
            rec = core.v5_inference(self.model, x, c, self.snr, self.cfg.train_channel, self.cfg, seed)
            psnr = core.psnr_each(x, rec).float().cpu().numpy()
            correct = []
            # The imported evaluator's weights and TTA policy remain fixed.
            for lo in range(0, len(rec), self.cfg.batch):
                correct.extend((self.classifier(rec[lo:lo+self.cfg.batch]).argmax(1)
                                == y[lo:lo+self.cfg.batch]).float().cpu().tolist())
            timing = core.v5_latency_measurement(self.model, x, c, self.snr, self.cfg.train_channel,
                                                 self.cfg, self.args, seed+789)
        finally:
            self.model.decoder_mode = old
        correct = np.asarray(correct)
        latency = timing['processing_ms'] if self.args.bo_latency_scope == 'transceiver_processing' else timing['end_to_end_ms']
        return dict(mean=[float(psnr.mean()), float(correct.mean()), latency],
                    sem=[float(psnr.std(ddof=1)/math.sqrt(len(psnr))),
                         max(float(correct.std(ddof=1)/math.sqrt(len(correct))), .5/len(correct)),
                         timing['processing_sem_ms']], n=len(psnr),
                    image_statistics=dict(ids=[f'{self.split}:{self.indices[i]}' for i in ids],
                                          psnr=psnr.tolist(), accuracy=correct.tolist()),
                    provenance=dict(split=self.split, source_cohort=self.cohort, channel=self.cfg.train_channel,
                        snr_db=self.snr, latency_scope=self.args.bo_latency_scope, channel_seed=int(seed),
                        real_images=self.cfg.profile == 'research', pool_images=len(self.indices),
                        decoder_mode=mode, action=action, timing=timing, payload_ratio=c/96.,
                        transmitted_ratio=core.transmitted_ratio(self.model, c)))


def controller_partitions(data, seed):
    """Preserve pretrained splits; allocate most gp_fit images to independent certification."""
    n = len(data['gp_fit'])
    order = np.random.default_rng(seed+707).permutation(n).tolist()
    middle = min(250, n//2)
    prior, certification = order[:middle], order[middle:]
    if len(prior) < 2 or len(certification) < 2:
        raise ValueError('Not enough disjoint controller validation images')
    return dict(prior=prior, certification=certification, online=list(range(len(data['gp_cal']))),
                source='original non-test validation partitions', canonical_test_used=False)


def calibration(model, classifier, data, cfg, args, snr, mode, partitions, folder, fingerprint):
    path = folder/'calibration.json'
    spec = dict(fingerprint=fingerprint, snr=snr, mode=mode, partitions=partitions,
        panel_size=args.controller_batch, beta=args.bo_beta, strict_accuracy=args.bo_accuracy,
        diagnostic_accuracy=args.diagnostic_accuracy, psnr=args.bo_psnr, delay_ms=args.bo_delay_ms,
        scope=args.bo_latency_scope, repeats=args.bo_calibration_repeats,
        latency_repeats=args.latency_repeats, symbol_rate=args.symbol_rate,
        implementation={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                        for name in ('v7_control.py', 'v7_gp.py')})
    if path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
        if result['spec'] != spec:
            raise ValueError('Calibration settings changed; choose a new --bo-tag')
        return result
    measure = RotatingMeasurement(model, classifier, data['gp_fit'], partitions['prior'], cfg, args,
                                  snr, mode, 'prior_validation', panel_size=len(partitions['prior']))
    records = {}
    for c in (6, 24, 48):
        key = f'c{c}_{mode}'
        raw = [measure(key, cfg.seed+70000+c*100+i) for i in range(args.bo_calibration_repeats)]
        records[key] = combine_images(raw)
    means = np.asarray([r['mean'] for r in records.values()])
    errors = np.asarray([r['sem'] for r in records.values()])
    population = (max(.03, float(np.median(errors[:, 0]))*math.sqrt(len(partitions['prior'])/len(partitions['online']))),
                  max(.005, .4/math.sqrt(len(partitions['online']))), .02)
    result = dict(spec=spec, records=records, mean=np.median(means, axis=0).tolist(),
        output_scale=np.maximum([2., .05, .08], .5*np.ptp(means, axis=0)+2*np.median(errors, axis=0)).tolist(),
        population_floor=list(population), online_prefill_count=0, fitted_on_test=False,
        threshold_rule='fixed user-declared constraints; never adapted to make expansion look successful')
    write_json(result, path)
    return result


def certify_recommendation(proposal, seed_action, measure, thresholds, sigma, repeats, folder, seed):
    """At most five predeclared rate backoffs; multiplicity included in sigma."""
    path = folder/'independent_certification.json'
    candidates = []
    if proposal is not None:
        c_text, mode = proposal.split('_', 1)
        c = int(c_text[1:])
        candidates = [proposal, f'c{min(48, c+4)}_{mode}', f'c{max(24, c)}_{mode}',
                      f'c{max(32, c)}_{mode}']
    if seed_action is not None:
        candidates.append(seed_action)
    candidates = sorted(set(candidates), key=lambda key: int(key.split('_')[0][1:]))
    spec = dict(proposal=proposal, seed_action=seed_action, thresholds=list(thresholds), sigma=sigma,
                repeats=repeats, pool=measure.cohort, random_seed=seed, candidates=candidates)
    if path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
        if result['spec'] != spec:
            raise ValueError('Independent certificate settings changed')
        return result
    checks, selected = [], None
    for index, action in enumerate(candidates):
        if core.STOP_REQUESTED:
            raise KeyboardInterrupt('BO state saved; certification can resume deterministically')
        raw = [measure(action, seed+1000*index+r) for r in range(repeats)]
        result = combine_images(raw)
        check = independent_certificate(result, thresholds, sigma)
        checks.append(dict(action=action, certificate=check, measurement=result))
        if check['passed']:
            selected = action
            break
    result = dict(spec=spec, gp_proposal=proposal, deployment_recommended_action=selected,
        independent_validation_passed=selected is not None, fallback_used=selected is not None and selected != proposal,
        checks=checks, maximum_candidate_checks=5, canonical_test_used_for_selection=False)
    write_json(result, path)
    return result


def controller_studies(model, classifier, data, cfg, args, fingerprint, episode_class=ImageAwareEpisode):
    partitions = controller_partitions(data, cfg.seed)
    write_json(partitions, Path(cfg.root)/'controller_partitions.json')
    modes, snrs = args.bo_modes.split(','), [float(v) for v in args.bo_snrs.split(',')]
    studies = ['fixed', 'diagnostic'] if args.bo_study == 'both' else [args.bo_study]
    if cfg.profile == 'debug':
        snrs = [15.]
    contexts = len(modes)*len(snrs)*len(studies)*args.controller_runs
    # Approximate normal one-sided intervals with a declared multiplicity allowance.
    sigma = max(args.bo_beta, NormalDist().inv_cdf(1-.05/(contexts*5*3)))
    root = Path(cfg.root)/'safe_bo'/(args.bo_tag+'_'+core.model_digest(model)[:10])
    summaries = []
    for mode in modes:
        for snr in snrs:
            context_folder = root/mode/f'{cfg.train_channel}_snr{snr:g}'
            context_folder.mkdir(parents=True, exist_ok=True)
            cal = calibration(model, classifier, data, cfg, args, snr, mode, partitions,
                              context_folder, fingerprint)
            online = RotatingMeasurement(model, classifier, data['gp_cal'], partitions['online'], cfg, args,
                                         snr, mode, 'online_validation')
            independent = RotatingMeasurement(model, classifier, data['gp_fit'], partitions['certification'], cfg,
                args, snr, mode, 'independent_controller_certification', panel_size=len(partitions['certification']))
            for study in studies:
                thresholds = (args.bo_psnr, args.bo_accuracy if study == 'fixed' else args.diagnostic_accuracy,
                              args.bo_delay_ms)
                for run in range(args.controller_runs):
                    folder = context_folder/study/f'run_{run:03d}'
                    actions = tuple(JointAction(c, mode, 1.) for c in core.CS)
                    config = JointBOConfig(actions=actions, thresholds=thresholds, seed_actions=(f'c48_{mode}',),
                        seed_repeats=args.bo_seed_repeats, confidence_sigma=args.bo_beta,
                        seed_confidence_sigma=args.bo_beta, length_scale=(args.bo_length_scale, .4),
                        output_scale=tuple(cal['output_scale']), prior_mean=tuple(cal['mean']),
                        latency_scope=args.bo_latency_scope, latency_cost_weight=0.,
                        seed=cfg.seed+run*101+int(snr*10),
                        threshold_provenance=dict(study=study, frozen_before_episode=True,
                            canonical_test_used=False, rule='fixed across runs and model versions'),
                        prior_provenance=dict(source='disjoint prior validation', fitted_on_test=False))
                    episode = episode_class(config, online.context(), online, folder,
                        population_floor=cal['population_floor'], max_queries=args.max_queries_per_action)
                    episode.run(args.controller_rounds, validation_evaluator=online,
                        stop_callback=lambda: core.STOP_REQUESTED,
                        round_callback=lambda row: print('V7_BO_ROUND', json.dumps(row), flush=True))
                    if core.STOP_REQUESTED:
                        raise KeyboardInterrupt('BO saved between completed measurements')
                    episode.render(animate=not args.no_animation)
                    summary = episode.summary()
                    proposal = summary['recommended_action']
                    certification = None
                    if proposal is not None:
                        certification = certify_recommendation(proposal, summary['seed_action'], independent, thresholds,
                            sigma, args.certification_repeats, folder, cfg.seed+90000+run*100)
                    chosen = certification['deployment_recommended_action'] if certification else None
                    render_progress(episode, folder, chosen)
                    summary.update(gp_recommended_action=proposal, recommended_action=chosen,
                        independent_certification=certification, snr_db=snr, run=run, study=study, mode=mode,
                        deployment_status='independently_certified' if chosen else 'no_independent_certificate',
                        thresholds=list(thresholds), directory=str(folder), exact_paper_reproduction=False,
                        canonical_test_used_for_selection=False)
                    if chosen is not None and args.bo_test_audit_images > 0:
                        ids = np.random.default_rng(cfg.seed+23000+run*17).permutation(len(data['test']))[
                              :min(args.bo_test_audit_images, len(data['test']))].tolist()
                        audit = RotatingMeasurement(model, classifier, data['test'], ids, cfg, args, snr, mode,
                            'canonical_test_post_episode_audit', panel_size=len(ids))
                        records = [audit(chosen, cfg.seed+95000+run*10+r) for r in range(args.certification_repeats)]
                        measured = combine_images(records)
                        mean = measured['mean']
                        measured['point_estimate_passes'] = bool(mean[0]>=thresholds[0] and mean[1]>=thresholds[1]
                                                                and mean[2]<=thresholds[2])
                        measured['used_for_selection'] = False
                        summary['test_audit'] = measured
                        write_json(measured, folder/'heldout_test_audit.json')
                    write_json(summary, folder/'summary.json')
                    summaries.append(summary)
                    pd.json_normalize(summaries).to_csv(root/'study_summary.csv', index=False)
                    print('V7_SAFE_BO', json.dumps(summary), flush=True)
    return summaries
