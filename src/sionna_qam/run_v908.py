#!/usr/bin/env python3
"""V908: compare Acc audit margins on frozen V907 proposals and common measurements."""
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
    p.add_argument('--gpu', default='1', help='Physical nvidia-smi GPU index, selected before importing torch')
    p.add_argument('--expected-gpu', default='H200')
    p.add_argument('--source-run', type=Path, default=home.parent/'v76/runs/v76_cuda_fix_gpu2_seed2026')
    p.add_argument('--base-run', type=Path, default=home.parent/'v6/runs/v6_research_awgn_h200_gpu3')
    p.add_argument('--data', type=Path, default=Path('/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz'))
    p.add_argument('--cache-root', type=Path, default=home.parent/'v6/data/cifar100')
    p.add_argument('--output', type=Path, default=home/'runs/v908_a79_gpu1')
    p.add_argument('--phase', choices=['all', 'control', 'reference', 'diagnostics', 'plot'], default='all')
    p.add_argument('--snrs', default='10')
    p.add_argument('--profiles', default='', help='Explicit profiles override the generated Acc/PSNR matrix')
    p.add_argument('--scenarios', default='stationary_awgn')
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
    p.add_argument('--reference-grid', choices=['none', 'coarse', 'full'], default='full', help='Separate posthoc plot measurements, never policy observations')
    p.add_argument('--reference-draws', type=int, default=32)
    p.add_argument('--reference-seed', type=int, default=902026)
    p.add_argument('--reference-modes', default='quality,balanced,slim')
    p.add_argument('--reference-channels', default='awgn,rayleigh')
    p.add_argument('--reference-cs', default='', help='Default all integers 6..48; explicit subset only for engineering checks')
    p.add_argument('--reuse-control', type=Path, help='Read-only completed V90/V90.1 control run; preserve its actual decisions')
    p.add_argument('--timing-warmups', type=int, default=20, help='Untimed hardware warmups for each selected R/mode/channel before steady-state latency measurement')
    p.add_argument('--latency-samples', type=int, default=3, help='Actual batch-one transceiver timings within each query')
    p.add_argument('--radius-c', type=int, default=3)
    p.add_argument('--probe-budget', type=int, default=96)
    p.add_argument('--min-information', type=float, default=.05)
    p.add_argument('--seed', type=int, default=905030)
    p.add_argument('--finishers', default='local24')
    p.add_argument('--completion-radius-c', type=int, default=6)
    p.add_argument('--completion-per-arm', type=int, default=4)
    p.add_argument('--reuse-reference', type=Path, help='Completed V902 measured reference, read only AFTER all new controls terminate')
    p.add_argument('--log-every', type=int, default=5)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--no-figures', action='store_true')
    p.add_argument('--backend', choices=['neural', 'analytic-debug'], default='neural', help='Analytic debug is an explicitly labelled engineering test, never a neural fallback')
    p.add_argument('--cpu-neural-smoke', action='store_true', help='Random untrained CPU networks; preflight only, never research scores')
    from v905_config import add_arguments
    add_arguments(p)
    from v906_experiment import add_arguments
    add_arguments(p)
    p.set_defaults(acc_thresholds='79', anchor_profiles='', diagnostic_draws=0, acc_gp_beta=2.8, acc_confirm_beta=2.8)
    return p


def main(argv=None):
    args = parser().parse_args(argv); home = Path(__file__).resolve().parent
    from v905_config import normalize
    from v906_experiment import validate_betas
    validate_betas(args)
    normalize(args)
    if args.cpu_neural_smoke and args.backend != 'neural':
        raise ValueError('Choose either analytic-debug or CPU neural smoke, not both')
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[key] = '1'
    os.environ['OMP_NUM_THREADS'] = str(args.cpu_threads)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from v76_io import read, write, file_sha
    from v80_common import immutable, code_hashes
    from device_bootstrap import server_run_lock
    from v905_study import plan, execute, collect, PROFILES, configure_profiles
    from v904_reference import measure_reference, ensure_controls_complete, import_reference,validate_reference_metadata
    from v904_online import NeuralBackend, AnalyticBackend, qualify_seeds
    from v904_final import FINISHERS
    from v905_plot import render, diagnostics
    from v907_report import paired_report
    from v908_audit_report import summarize_audit_beta
    for name in ('source_run', 'base_run', 'data', 'cache_root', 'output'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.output == home or args.output.is_relative_to(home) and args.output.relative_to(home).parts[0] != 'runs':
        raise ValueError('Use package/runs/... or an output outside the source tree')
    if args.phase == 'plot':
        with server_run_lock(args.output):
            collect(args.output); render(args.output); paired_report(args.output)
            summarize_audit_beta(args.output)
            diagnostics(args.output)
        return 0
    if args.reuse_control is not None: raise ValueError('V904 requires fresh control comparisons; use --reuse-reference only')
    if args.reuse_reference is not None: args.reuse_reference=args.reuse_reference.expanduser().resolve()
    args.finishers=args.finishers.split(',')
    if not args.finishers or len(set(args.finishers))!=len(args.finishers) or set(args.finishers)-set(FINISHERS):
        raise ValueError('Invalid terminal comparison cases')
    if not 1<=args.completion_radius_c<=12 or not 2<=args.completion_per_arm<=6:
        raise ValueError('Require local radius1..12 and per-arm confirmation2..6')
    args.snrs = sorted(set(float(x) for x in args.snrs.split(',')), reverse=True)
    args.reference_modes=args.reference_modes.split(',')
    args.reference_channels=args.reference_channels.split(',')
    args.reference_cs=([int(c) for c in args.reference_cs.split(',')] if args.reference_cs else
        list(range(6,49)) if args.reference_grid=='full' else [6,8,10,12,16,20,24,28,32,36,40,44,48])
    if not args.reference_modes or len(set(args.reference_modes))!=len(args.reference_modes) or set(args.reference_modes)-{'quality','balanced','slim'}:
        raise ValueError('Invalid/duplicate reference modes')
    if not args.reference_channels or len(set(args.reference_channels))!=len(args.reference_channels) or set(args.reference_channels)-{'awgn','rayleigh'}:
        raise ValueError('Invalid/duplicate reference channels')
    if not args.reference_cs or len(set(args.reference_cs))!=len(args.reference_cs) or any(not 6<=c<=48 for c in args.reference_cs):
        raise ValueError('Invalid/duplicate measured R grid')
    args.reference_cs=sorted(args.reference_cs)
    if args.reference_draws<2:raise ValueError('At least two actual reference repeats required')
    configure_profiles(args)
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
    for name, expected in read(home/'reference_inputs/v907_core_sha256.json').items():
        if file_sha(home/name) != expected: raise ValueError('Frozen core source changed: ' + name)
    args.profile = 'debug' if args.cpu_neural_smoke else 'research'
    args.snr = args.snrs[0]
    from v906_experiment import operating_jobs
    jobs = operating_jobs(plan(args), args)
    if (args.acc_gp_beta,args.acc_confirm_beta) != (2.8,2.8) or args.profiles != ['P31_A79'] or args.finishers != ['local24']:
        raise ValueError('V907 compares V906 local24 versus fresh terminal validation on the same both28 P31_A79 trace')
    if args.audit_draws != 3 or args.delay_ms != 100.:
        raise ValueError('V907 preserves the original three audit draws and 100 ms QoS threshold')
    for job in jobs:
        job['endpoint_comparison'] = dict(draws=3, radius_c=8, candidates=6,
            validation_beta=3.2, scope='fixed confirm plus tune; audit excluded')
    from v905_config import sizing
    workload=sizing(args,jobs)
    workload['maximum_extra_terminal_validation_queries'] = 18*len(jobs)
    workload['maximum_extra_terminal_validation_image_evaluations'] = 18*len(jobs)*(args.round_images+1500)
    workload['maximum_additional_audit_queries'] = args.audit_draws*len(jobs)
    workload['maximum_additional_audit_image_evaluations'] = args.audit_draws*1250*len(jobs)
    workload['extra_audit_requests_for_beta_comparison'] = 0
    with server_run_lock(args.output):
        settings = dict(version='90.8', args={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()
            if k not in ('phase','preflight_only','no_figures')}, code=code_hashes(),
            execution=('CPU_RANDOM_NEURAL_SMOKE_NOT_RESEARCH' if args.cpu_neural_smoke else
                'actual_neural_per_query' if args.backend == 'neural' else 'ANALYTIC_ENGINEERING_FIXTURE'),
            cached_QoS_queries=0, neural_training=False,
            GP_model_and_slimmable_unchanged=True,
            operating_accuracy_bounds=dict(gp=args.acc_gp_beta, empirical=args.acc_confirm_beta),
            seed_and_terminal_checks_use_original_beta=True,
            diagnostics_policy_input=False, diagnostics_audit_images_used=False,
            threshold_pairing='one shared Acc79 control trace for both endpoints', source_images_aligned_across_rounds=True,
            paired_randomness='Same image/noise/h/pilots per logical round for both methods; new stream per round and repetition',
            physics='Fixed nominal SNR within trace; AWGN/slow-Rayleigh type changes only',
            latency='Steady-state batch-one transceiver GPU times after untimed per-configuration warmup; startup/warmup cost retained separately in ledger',
            prequalification='Unmodified original max-R seeds; no diverse initialization',
            channel_change_information='Externally known after the first changed-channel observation; reset applies next decision',
            methods=['no_reset','reset'],automatic_change_detector_used=False,
            posthoc_reference='Matched control images, full integer R grid and repeated paired channel draws AFTER all control traces; never policy input',
            reference_interpolation=False,reference_monotone_fit=False,
            control_reuse=None,reference_reuse=str(args.reuse_reference) if args.reuse_reference else None,
            terminal_comparison='paired V907 endpoints on a single both28 control prefix',
            audit_beta_comparison=dict(accuracy_betas=[3.2,2.8,2.4], psnr_delay_beta=3.2,
                frozen_candidate_for_all_betas=True, extra_audit_queries_for_beta_comparison=0,
                affects_candidate_selection=False, primary_endpoint='V907'),
            endpoint_validation=dict(role='confirm_plus_tune', unique_images=args.round_images+1500,
                repeats=3, candidate_limit=6, radius_c=8, validation_beta=3.2,
                reads_audit=False, updates_GP=False, candidates_locked_before_audit=True),
            terminal_protocol=dict(operating_accuracy_beta=2.8,legacy_selection_beta=3.8,independent_audit_beta=3.2,
                audit_rule_unchanged=True,candidate_frozen_before_audit=True,no_retry_after_audit=True),
            GP_model=dict(kernel='matern',length=.35,cold_scale=[6.,.12,3.],psnr_latency_beta=3.2,final_beta=3.8),
            resume='Completed traces skipped; incomplete trace deterministically reexecuted; physical reruns retained in append-only ledger')
        immutable(args.output/'settings.json', settings); immutable(args.output/'plan.json', jobs)
        immutable(args.output/'planned_workload.json',workload)
        print('V908_PLANNED_WORKLOAD',workload,flush=True)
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
            if args.reuse_reference:validate_reference_metadata(args.reuse_reference,backend,args)
            if args.preflight_only or args.cpu_neural_smoke:
                for mode,c,ctx in [('quality',48,'rayleigh'),('balanced',16,'awgn'),('slim',6,'awgn')]:
                    backend.measure(f'{ctx}{args.snrs[0]:g}',f'c{c}_{mode}','preflight',backend.roles['guard'][:16],
                        ['preflight',args.seed,mode,c],meta=dict(purpose='GPU_preflight'))
                frozen = backend.verify_frozen()
                write(dict(status='preflight_passed', source_kind=backend.kind, planned_traces=len(jobs),
                    compute='Actual neural forward, no score bank' if args.backend == 'neural' else 'Explicit analytic fixture', **frozen), args.output/'run_status.json')
                reference_mode = ('disabled' if args.reference_grid == 'none' else
                                  'reuse_after_controls' if args.reuse_reference else 'new_measurements_after_controls')
                print('V908_PREFLIGHT_PASSED', backend.hardware, args.output,
                    dict(reference_mode=reference_mode,
                         comparison_traces=len(jobs),finishers=args.finishers,
                         reference_cells=workload['full_reference_image_evaluations']//args.round_images,
                         images_per_reference_cell=args.round_images,reference_draws=args.reference_draws),flush=True); return 0
            write(dict(status='running',planned_traces=len(jobs),source_kind=backend.kind),args.output/'run_status.json')
            guards={}
            for snr in args.snrs:
                if STOP:raise KeyboardInterrupt('Stopped before original seed qualification')
                guards[snr]=qualify_seeds(backend,snr,args.output/'calibration'/f'snr{snr:g}'/'guard_measurements.json')
            if args.phase not in ('reference','diagnostics'):
                for index,job in enumerate(jobs):
                    if STOP:raise KeyboardInterrupt('Stopped before next trace')
                    execute(backend,job,guards[job['snr']],args.output,stop=lambda:STOP)
                    write(dict(status='running',processed_jobs=index+1,planned_traces=len(jobs)),args.output/'run_status.json')
            ensure_controls_complete(args.output)
            # Reference is strictly posthoc. No BO decision has access to it.
            if args.phase in ('all','reference') and args.reference_grid!='none':
                if args.reuse_reference:import_reference(args.reuse_reference,args.output,backend,args)
                else:measure_reference(backend,args,stop=lambda:STOP)
            if args.phase in ('all','diagnostics') and args.diagnostic_draws:
                from v905_diagnostics import run_diagnostics
                run_diagnostics(backend,args,stop=lambda:STOP)
            audit = collect(args.output)
            if not args.no_figures: render(args.output)
            paired_report(args.output, make_figure=not args.no_figures)
            summarize_audit_beta(args.output, make_figure=not args.no_figures)
            frozen = backend.verify_frozen()
            write(dict(status='completed',source_kind=backend.kind,planned_traces=len(jobs),accounting=audit,
                physical_calls_this_process=backend.ledger.queries,physical_images_this_process=backend.ledger.images,
                model_forward_calls_this_process=backend.ledger.model_calls,
                all_control_comparisons_fresh=True,
                reference_status=read(args.output/'reference_status.json') if (args.output/'reference_status.json').exists() else None,**frozen),args.output/'run_status.json')
            diagnostics(args.output)
            print('V908_COMPLETED',args.output/'v908_diagnostics.zip',flush=True)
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
