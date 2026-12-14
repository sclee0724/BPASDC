"""Actual joint rate/decoder-WIDTH Safe BO; no fixed receiver shortcut."""
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd
import torch
import bpasdc_v6_engine as core
from v6_control import JointAction, JointBOConfig
from v71_control import BudgetAwareEpisode
from v7_control import RotatingMeasurement, controller_partitions
from v7_gp import combine_images, independent_certificate
from v7_io import write_json
from v73_model import MODES, executed_compute


class JointWidthMeasurement(RotatingMeasurement):
    def context(self):
        return dict(super().context(), decoder_control='independent active width',
                    decoder_modes=list(MODES), dense_then_mask=False)

    def __call__(self, action, seed):
        mode = str(action).split('_', 1)[1]
        if mode not in MODES:
            raise ValueError('Unknown width subnet')
        previous = self.mode
        self.mode = mode
        try:
            result = super().__call__(action, seed)
        finally:
            self.mode = previous
        c = int(action.split('_', 1)[0][1:])
        with self.model.budget(mode):
            result['provenance']['decoder_widths'] = list(self.model.decoder_widths(c))
            result['provenance']['refinement_width'] = self.model.refiner.active_width(mode)
        return result


class JointWidthEpisode(BudgetAwareEpisode):
    def summary(self):
        r = super().summary()
        r.update(search_domain='joint payload c and independent decoder width profile',
            receiver_coordinate='legacy depth column stores normalized executed decoder MACs at c48',
            objective='payload c/96 + predeclared weight * measured processing latency_ms',
            algorithm_scope='empirical GP credible-bound SafeOpt variant; no distribution-free guarantee')
        return r


def calibration(model, classifier, data, cfg, args, snr, parts, folder, fingerprint, modes):
    path = folder / 'calibration.json'
    spec = dict(fingerprint=fingerprint, modes=modes, snr=snr, parts=parts,
        thresholds=[args.bo_psnr, args.bo_accuracy, args.diagnostic_accuracy, args.bo_delay_ms],
        latency_scope=args.bo_latency_scope, latency_repeats=args.latency_repeats,
        latency_warmups=args.latency_warmups, symbol_rate=args.symbol_rate,
        repeats=args.bo_calibration_repeats, beta=args.bo_beta,
        rate_kernel=args.bo_length_scale, width_kernel=args.bo_width_length_scale,
        objective_latency_weight=args.bo_latency_cost_weight,
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if path.exists():
        r = json.loads(path.read_text(encoding='utf-8'))
        if r['spec'] != spec:
            raise ValueError('Calibration changed; choose a new --bo-tag')
        return r
    measure = JointWidthMeasurement(model, classifier, data['gp_fit'], parts['prior'], cfg, args,
        snr, 'joint_width', 'prior_validation', panel_size=len(parts['prior']))
    records = {}
    for mode in modes:
        for c in (6, 24, 48):
            key = f'c{c}_{mode}'
            records[key] = combine_images([measure(key, cfg.seed + c * 100 + j + 70000)
                                          for j in range(args.bo_calibration_repeats)])
    means = np.asarray([v['mean'] for v in records.values()])
    errors = np.asarray([v['sem'] for v in records.values()])
    floor = (max(.03, float(np.median(errors[:, 0])) * math.sqrt(len(parts['prior']) / len(parts['online']))),
             max(.005, .4 / math.sqrt(len(parts['online']))), .02)
    r = dict(spec=spec, records=records, mean=np.median(means, 0).tolist(),
        output_scale=np.maximum([2., .05, .08], .5 * np.ptp(means, 0) + 2 * np.median(errors, 0)).tolist(),
        population_floor=list(floor), online_prefill_count=0, fitted_on_test=False,
        threshold_rule='user-declared fixed constraints; no adaptation to manufacture expansion')
    write_json(r, path)
    return r


def certify(proposal, seed_action, measure, thresholds, sigma, repeats, folder, seed, allowed_modes=MODES):
    c_text, mode = proposal.split('_', 1)
    c = int(c_text[1:])
    candidates = [proposal]
    if mode != 'quality':
        candidates += [f'c{c}_{m}' for m in MODES[MODES.index(mode) + 1:] if m in allowed_modes]
    candidates += [f'c{min(48, c + 4)}_quality', seed_action]
    candidates = list(dict.fromkeys(v for v in candidates if v is not None))
    assert len(candidates) <= 5
    spec = dict(proposal=proposal, seed_action=seed_action, candidates=candidates,
        thresholds=list(thresholds), sigma=sigma, repeats=repeats, cohort=measure.cohort, seed=seed)
    path = folder / 'independent_certification.json'
    if path.exists():
        r = json.loads(path.read_text(encoding='utf-8'))
        if r['spec'] != spec:
            raise ValueError('Certification changed; choose a new BO tag')
        return r
    checks, selected = [], None
    for i, action in enumerate(candidates):
        if core.STOP_REQUESTED:
            raise KeyboardInterrupt('Certification can resume deterministically')
        raw = [measure(action, seed + 1000 * i + j) for j in range(repeats)]
        measured = combine_images(raw)
        check = independent_certificate(measured, thresholds, sigma)
        checks.append(dict(action=action, measurement=measured, certificate=check))
        if check['passed']:
            selected = action
            break
    r = dict(spec=spec, deployment_recommended_action=selected, gp_proposal=proposal,
        independent_validation_passed=selected is not None,
        fallback_used=selected is not None and selected != proposal,
        checks=checks, maximum_candidate_checks=5, canonical_test_used_for_selection=False)
    write_json(r, path)
    return r


def render_joint(episode, folder, animate=True):
    rows, snapshots = episode.rows, episode.snapshots
    fig, axes = core.plt.subplots(6, 1, figsize=(10, 12), sharex=True)
    if rows:
        rounds = [r['round'] for r in rows]
        for axis, metric, th in zip(axes[:3], ('psnr_db', 'accuracy', 'latency_ms'), episode.config.thresholds):
            axis.plot(rounds, [r[metric] for r in rows], '.-')
            axis.axhline(th, color='tab:red', ls='--')
            axis.set_ylabel(metric)
        axes[3].step(rounds, [r['payload_rate'] for r in rows], where='post')
        axes[3].set_ylabel('payload c/96')
        axes[4].step(rounds, [MODES.index(r['mode']) for r in rows], where='post')
        axes[4].set_yticks(range(3), MODES)
        axes[4].set_ylabel('active RX width')
        axes[5].step(rounds, [r['safe_count_after'] for r in rows], where='post')
        axes[5].set_ylabel('GP safe actions')
    else:
        axes[0].text(.5, .5, episode.state['status'], transform=axes[0].transAxes, ha='center')
    for axis in axes:
        axis.grid(alpha=.2)
    axes[-1].set_xlabel('Actual online measurement round')
    fig.tight_layout()
    fig.savefig(folder / 'control_progress.png', dpi=140)
    core.plt.close(fig)
    if not snapshots:
        return
    modes = list(dict.fromkeys(a.mode for a in episode.config.actions))
    cs = sorted(set(a.c for a in episode.config.actions))
    def draw(snap, ax):
        matrix = np.zeros((len(modes), len(cs)))
        for action, safe in zip(episode.config.actions, snap['safe']):
            matrix[modes.index(action.mode), cs.index(action.c)] = safe
        ax.imshow(matrix, aspect='auto', origin='lower', vmin=0, vmax=1, cmap='Blues',
                  extent=[cs[0] - .5, cs[-1] + .5, -.5, len(modes) - .5])
        ax.set_yticks(range(len(modes)), modes)
        ax.set(xlabel='Transmitted channels c', title=f"Measured posterior, round {snap['round']}")
        key = snap.get('selected_action')
        if key:
            c, mode = key.split('_', 1)
            ax.scatter([int(c[1:])], [modes.index(mode)], c='tab:orange', marker='x', s=60)
        for action, expand in zip(episode.config.actions, snap['expanders']):
            if expand:
                ax.scatter([action.c], [modes.index(action.mode)], c='tab:green', marker='+', s=35)
    points = sorted(set(np.linspace(0, len(snapshots) - 1, min(6, len(snapshots)), dtype=int)))
    fig, axes = core.plt.subplots(len(points), 1, figsize=(10, max(3, 2.2 * len(points))), squeeze=False)
    for ax, index in zip(axes[:, 0], points):
        draw(snapshots[index], ax)
    fig.suptitle('GP credible safe set: blue = certified, orange = query, green = possible expander')
    fig.tight_layout()
    fig.savefig(folder / 'joint_width_safe_frontier.png', dpi=140)
    core.plt.close(fig)
    if animate:
        import io
        from PIL import Image
        frames = []
        for index in sorted(set(np.linspace(0, len(snapshots) - 1, min(32, len(snapshots)), dtype=int))):
            fig, ax = core.plt.subplots(figsize=(8, 3))
            draw(snapshots[index], ax)
            fig.tight_layout()
            out = io.BytesIO()
            fig.savefig(out, format='png', dpi=90)
            frames.append(Image.open(io.BytesIO(out.getvalue())).convert('RGB'))
            core.plt.close(fig)
        frames[0].save(folder / 'joint_width_safe_expansion.gif', save_all=True,
                       append_images=frames[1:], duration=250, loop=0)


def controller_studies(model, classifier, data, cfg, args, fingerprint):
    parts = controller_partitions(data, cfg.seed)
    write_json(parts, Path(cfg.root) / 'controller_partitions.json')
    modes = args.bo_modes.split(',')
    if 'quality' not in modes:
        raise ValueError('Include quality to provide a declared largest-width seed')
    snrs = [15.] if cfg.profile == 'debug' else [float(v) for v in args.bo_snrs.split(',')]
    studies = ['fixed', 'diagnostic'] if args.bo_study == 'both' else [args.bo_study]
    sigma = max(args.bo_beta, NormalDist().inv_cdf(1 - .05 / (len(snrs) * len(studies) * args.controller_runs * 5 * 3)))
    compute = {m: executed_compute(model, 48, m)['decoder_macs'] for m in modes}
    coordinates = {m: compute[m] / compute['quality'] for m in modes}
    root = Path(cfg.root) / 'safe_bo' / (args.bo_tag + '_' + core.model_digest(model)[:10])
    summaries = []
    for snr in snrs:
        folder = root / f'{cfg.train_channel}_snr{snr:g}'
        folder.mkdir(parents=True, exist_ok=True)
        cal = calibration(model, classifier, data, cfg, args, snr, parts, folder, fingerprint, modes)
        online = JointWidthMeasurement(model, classifier, data['gp_cal'], parts['online'], cfg, args,
                                       snr, 'joint_width', 'online_validation')
        independent = JointWidthMeasurement(model, classifier, data['gp_fit'], parts['certification'], cfg, args,
            snr, 'joint_width', 'independent_controller_certification', panel_size=len(parts['certification']))
        for study in studies:
            thresholds = (args.bo_psnr, args.bo_accuracy if study == 'fixed' else args.diagnostic_accuracy, args.bo_delay_ms)
            for run in range(args.controller_runs):
                target = folder / study / f'run_{run:03d}'
                config = JointBOConfig(actions=tuple(JointAction(c, m, coordinates[m]) for c in core.CS for m in modes),
                    thresholds=thresholds, seed_actions=('c48_quality',), seed_repeats=args.bo_seed_repeats,
                    confidence_sigma=args.bo_beta, seed_confidence_sigma=args.bo_beta,
                    length_scale=(args.bo_length_scale, args.bo_width_length_scale),
                    output_scale=tuple(cal['output_scale']), prior_mean=tuple(cal['mean']),
                    latency_scope=args.bo_latency_scope, latency_cost_weight=args.bo_latency_cost_weight,
                    seed=cfg.seed + run * 101 + int(snr * 10),
                    threshold_provenance=dict(study=study, frozen_before_episode=True, canonical_test_used=False),
                    prior_provenance=dict(source='disjoint prior validation', fitted_on_test=False))
                episode = JointWidthEpisode(config, online.context(), online, target,
                    population_floor=cal['population_floor'], max_queries=args.max_queries_per_action)
                episode.run(args.controller_rounds, validation_evaluator=online,
                    stop_callback=lambda: core.STOP_REQUESTED,
                    round_callback=lambda row: print('V73_BO_ROUND', json.dumps(row), flush=True))
                if core.STOP_REQUESTED:
                    raise KeyboardInterrupt('BO state saved after completed measurement')
                summary = episode.summary()
                proposal = summary['recommended_action']
                certificate = certify(proposal, summary['seed_action'], independent, thresholds, sigma,
                    args.certification_repeats, target, cfg.seed + 90000 + run * 100, modes) if proposal else None
                chosen = certificate['deployment_recommended_action'] if certificate else None
                render_joint(episode, target, not args.no_animation)
                summary.update(gp_recommended_action=proposal, recommended_action=chosen,
                    independent_certification=certificate, snr_db=snr, run=run, study=study,
                    thresholds=list(thresholds), decoder_compute_coordinates=coordinates,
                    deployment_status='independently_certified' if chosen else 'no_independent_certificate',
                    directory=str(target), canonical_test_used_for_selection=False)
                write_json(summary, target / 'summary.json')
                summaries.append(summary)
                pd.json_normalize(summaries).to_csv(root / 'study_summary.csv', index=False)
                print('V73_SAFE_BO', json.dumps(summary), flush=True)
    return summaries
