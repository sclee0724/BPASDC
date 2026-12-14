#!/usr/bin/env python3
"""Actual per-query transceiver inference with fresh noise and slow fading."""
import argparse
import os
from pathlib import Path
import signal
import sys
import traceback

STOP = False


def parser():
    home = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', default='0', help='Physical nvidia-smi GPU index, selected before importing torch')
    p.add_argument('--expected-gpu', default='H200')
    p.add_argument('--source-run', type=Path, default=home.parent/'v76/runs/v76_cuda_fix_gpu2_seed2026')
    p.add_argument('--base-run', type=Path, default=home.parent/'v6/runs/v6_research_awgn_h200_gpu3')
    p.add_argument('--data', type=Path, default=Path('/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz'))
    p.add_argument('--cache-root', type=Path, default=home.parent/'v6/data/cifar100')
    p.add_argument('--output', type=Path, default=home/'runs/v901_online_gpu0')
    p.add_argument('--phase', choices=['all', 'control', 'plot'], default='all')
    p.add_argument('--snrs', default='20,15,10')
    p.add_argument('--profiles', default='P35_A78,P31_A75', help='Optional extras: P28_A70,P31_A79,P35_A80')
    p.add_argument('--scenarios', default='stationary_awgn,stationary_rayleigh,awgn_to_rayleigh,channel_roundtrip')
    p.add_argument('--runs', type=int, default=3, help='Fresh paired channel streams; fixed image panel per trace')
    p.add_argument('--round-images', type=int, default=1000, help='Aligned source images per online round, max1000; retained to preserve clustered GP statistics')
    p.add_argument('--batch-size', type=int, default=128, help='Inference micro batch only, not controller image count')
    p.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--pre-rounds', type=int, default=60)
    p.add_argument('--post-rounds', type=int, default=100)
    p.add_argument('--return-rounds', type=int, default=60)
    p.add_argument('--delay-ms', type=float, default=100.)
    p.add_argument('--guard-draws', type=int, default=3)
    p.add_argument('--audit-draws', type=int, default=3)
    p.add_argument('--reference-grid', choices=['none', 'coarse', 'full'], default='coarse', help='Separate posthoc plot measurements, never policy observations')
    p.add_argument('--reference-draws', type=int, default=3)
    p.add_argument('--timing-warmups', type=int, default=20, help='Untimed hardware warmups for each selected R/mode/channel before steady-state latency measurement')
    p.add_argument('--latency-samples', type=int, default=3, help='Actual batch-one transceiver timings within each query')
    p.add_argument('--radius-c', type=int, default=3)
    p.add_argument('--probe-budget', type=int, default=96)
    p.add_argument('--min-information', type=float, default=.05)
    p.add_argument('--seed', type=int, default=90026)
    p.add_argument('--log-every', type=int, default=5)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--no-figures', action='store_true')
    p.add_argument('--backend', choices=['neural', 'analytic-debug'], default='neural', help='Analytic debug is an explicitly labelled engineering test, never a neural fallback')
    p.add_argument('--cpu-neural-smoke', action='store_true', help='Random untrained CPU networks; preflight only, never research scores')
    return p


def main(argv=None):
    args = parser().parse_args(argv); home = Path(__file__).resolve().parent
    if args.cpu_neural_smoke and args.backend != 'neural':
        raise ValueError('Choose either analytic-debug or CPU neural smoke, not both')
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[key] = '1'
    os.environ['OMP_NUM_THREADS'] = str(args.cpu_threads)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from v76_io import read, write, file_sha
    from v80_common import immutable, code_hashes
    from device_bootstrap import server_run_lock
    from v90_study import plan, execute, collect, reference_grid, PROFILES
    from v901_online import NeuralBackend, AnalyticBackend, qualify_seeds
    from v901_plot import render, diagnostics
    for name in ('source_run', 'base_run', 'data', 'cache_root', 'output'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.output == home or args.output.is_relative_to(home) and args.output.relative_to(home).parts[0] != 'runs':
        raise ValueError('Use package/runs/... or an output outside the source tree')
    if args.phase == 'plot':
        with server_run_lock(args.output):
            collect(args.output); render(args.output); diagnostics(args.output)
        return 0
    args.snrs = sorted(set(float(x) for x in args.snrs.split(',')), reverse=True)
    args.profiles = args.profiles.split(','); args.scenarios = args.scenarios.split(',')
    if not args.snrs or any(not -10 <= s <= 30 for s in args.snrs): raise ValueError('SNR out of range')
    if not args.profiles or len(set(args.profiles)) != len(args.profiles) or set(args.profiles)-set(PROFILES):
        raise ValueError('Invalid/duplicate profile')
    allowed = {'stationary_awgn','stationary_rayleigh','awgn_to_rayleigh','channel_roundtrip'}
    if not args.scenarios or len(set(args.scenarios)) != len(args.scenarios) or set(args.scenarios)-allowed:
        raise ValueError('Invalid/duplicate scenario')
    if args.timing_warmups < 1: raise ValueError('At least one hardware warmup is required')
    if min(args.runs, args.cpu_threads, args.pre_rounds, args.post_rounds, args.return_rounds, args.batch_size,
           args.guard_draws, args.audit_draws, args.reference_draws, args.latency_samples, args.log_every) < 1:
        raise ValueError('Positive execution budgets required')
    if not 16 <= args.round_images <= 1000 or args.latency_samples > args.round_images:
        raise ValueError('Require 16<=round-images<=1000 and latency-samples<=round-images')
    if not 1 <= args.radius_c <= 48 or args.probe_budget < 6 or args.delay_ms <= 0 or args.min_information < 0:
        raise ValueError('Invalid controller parameters')
    for name, expected in read(home/'reference_inputs/v90_frozen_core_sha256.json').items():
        if file_sha(home/name) != expected: raise ValueError('Frozen core source changed: ' + name)
    args.profile = 'debug' if args.cpu_neural_smoke else 'research'
    args.snr = args.snrs[0]
    jobs = plan(args)
    with server_run_lock(args.output):
        settings = dict(version='90.1', args={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()
            if k not in ('phase','preflight_only','no_figures')}, code=code_hashes(),
            execution=('CPU_RANDOM_NEURAL_SMOKE_NOT_RESEARCH' if args.cpu_neural_smoke else
                'actual_neural_per_query' if args.backend == 'neural' else 'ANALYTIC_ENGINEERING_FIXTURE'),
            cached_QoS_queries=0, neural_training=False,
            GP_and_slimmable_core_unchanged=True, source_images_aligned_across_rounds=True,
            paired_randomness='Same image/noise/h/pilots per logical round for both methods; new stream per round and repetition',
            physics='Fixed nominal SNR within trace; AWGN/slow-Rayleigh type changes only',
            latency='Steady-state batch-one transceiver GPU times after untimed per-configuration warmup; startup/warmup cost retained separately in ledger',
            prequalification='Only max-R seeds on guard images; no channel-change detector or detector calibration',
            channel_change_information='Externally known after the first changed-channel observation; reset applies next decision',
            methods=['no_reset','reset'],automatic_change_detector_used=False,
            posthoc_reference='Optional separate images AFTER all control traces; never read by decide/observe',
            resume='Completed traces skipped; incomplete trace deterministically reexecuted; physical reruns retained in append-only ledger')
        immutable(args.output/'settings.json', settings); immutable(args.output/'plan.json', jobs)
        for name, sha in settings['code'].items():
            target = args.output/'source_code'/name
            if target.exists() and file_sha(target) != sha: raise ValueError('Source snapshot changed')
            if not target.exists(): target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((home/name).read_bytes())
        if args.backend == 'neural' and not args.cpu_neural_smoke and not args.data.exists():
            raise FileNotFoundError('Existing local CIFAR-100 archive/directory required: ' + str(args.data))
        backend = None
        try:
            backend = NeuralBackend(args) if args.backend == 'neural' else AnalyticBackend(args)
            hardware = dict(backend.hardware); hardware.pop('previous_visible_devices', None)
            immutable(args.output/'model_provenance.json', dict(model_digest=backend.selected, hardware=hardware, provenance=backend.provenance,
                source_kind=backend.kind))
            immutable(args.output/'data_roles.json', dict(ids=backend.ids, roles=backend.roles, round_images=args.round_images))
            if args.preflight_only or args.cpu_neural_smoke:
                for mode,c,ctx in [('quality',48,'rayleigh'),('balanced',16,'awgn'),('slim',6,'awgn')]:
                    backend.measure(f'{ctx}{args.snrs[0]:g}',f'c{c}_{mode}','preflight',backend.roles['guard'][:16],
                        ['preflight',args.seed,mode,c],meta=dict(purpose='GPU_preflight'))
                frozen = backend.verify_frozen()
                write(dict(status='preflight_passed', source_kind=backend.kind, planned_traces=len(jobs),
                    compute='Actual neural forward, no score bank' if args.backend == 'neural' else 'Explicit analytic fixture', **frozen), args.output/'run_status.json')
                print('V90_PREFLIGHT_PASSED', backend.hardware, args.output, flush=True); return 0
            write(dict(status='running',planned_traces=len(jobs),source_kind=backend.kind),args.output/'run_status.json')
            guards = {}
            for snr in args.snrs:
                guards[snr] = qualify_seeds(backend,snr,args.output/'calibration'/f'snr{snr:g}'/'guard_measurements.json')
            for index, job in enumerate(jobs):
                if STOP: raise KeyboardInterrupt('Stopped before next trace')
                execute(backend,job,guards[job['snr']],args.output,stop=lambda:STOP)
                write(dict(status='running',processed_jobs=index+1,planned_traces=len(jobs)),args.output/'run_status.json')
            # Measured after ALL decisions. This output cannot influence a trace.
            if args.phase == 'all': reference_grid(backend,args,stop=lambda:STOP)
            audit = collect(args.output)
            if not args.no_figures: render(args.output)
            frozen = backend.verify_frozen()
            write(dict(status='completed',source_kind=backend.kind,planned_traces=len(jobs),accounting=audit,
                physical_calls_this_process=backend.ledger.queries,physical_images_this_process=backend.ledger.images,
                model_forward_calls_this_process=backend.ledger.model_calls,**frozen),args.output/'run_status.json')
            diagnostics(args.output)
            print('V90_COMPLETED',args.output/'v90_diagnostics.zip',flush=True)
        except BaseException as exc:
            status = 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
            write(dict(status=status,error=str(exc),resume='Rerun identical command; completed traces are skipped'),args.output/'run_status.json')
            traceback.print_exc(); diagnostics(args.output)
            if isinstance(exc,KeyboardInterrupt): return 130
            raise
    return 0


def request_stop(signum, frame):
    global STOP
    STOP = True


if __name__ == '__main__':
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    raise SystemExit(main())
