#!/usr/bin/env python3
"""Tune a FIXED accuracy operating target on development roles, then confirm."""
import argparse
import os
from pathlib import Path
import signal
import sys
import traceback

STOP = False
OWNED = None


def parser():
    home = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['all', 'develop', 'confirm', 'plot'], default='all')
    p.add_argument('--bank', type=Path, default=home.parent/'v77/runs/v77_gpu2/measurement_bank')
    p.add_argument('--output', type=Path, default=home/'runs/v81_accuracy20_gpu1')
    p.add_argument('--gpu', default='1', help='Run label only: existing-bank controller experiments use CPU, no CUDA forwards')
    p.add_argument('--snr', type=float, default=20.)
    p.add_argument('--psnr', type=float, default=35.)
    p.add_argument('--delay-ms', type=float, default=100.)
    p.add_argument('--accuracy-grid', default='.75,.77,.78,.785,.79,.795,.80,.81')
    p.add_argument('--baseline-accuracy', type=float, default=.75)
    p.add_argument('--no-anchor79', dest='include_anchor79', action='store_false')
    p.add_argument('--budget', choices=['smoke', 'research', 'extended'], default='research')
    p.add_argument('--runs', type=int, default=5); p.add_argument('--dev-runs', type=int, default=3)
    p.add_argument('--pre-rounds', type=int, default=60); p.add_argument('--post-rounds', type=int, default=100)
    p.add_argument('--return-rounds', type=int, default=60)
    p.add_argument('--dev-pre', type=int, default=30); p.add_argument('--dev-post', type=int, default=80)
    p.add_argument('--shortlist', type=int, default=2)
    p.add_argument('--development-risk', type=float, default=.01)
    p.add_argument('--min-progress-fraction', type=float, default=.8)
    p.add_argument('--min-stable-fraction', type=float, default=2/3)
    p.add_argument('--min-proxy-fraction', type=float, default=.8)
    p.add_argument('--min-active-fraction', type=float, default=.5)
    p.add_argument('--target-extra-channels', type=float, default=2.)
    p.add_argument('--max-extra-channels', type=int, default=8)
    p.add_argument('--watchdogs', default='0,2'); p.add_argument('--pilots', default='16')
    p.add_argument('--detector-lock', type=Path)
    p.add_argument('--jobs', type=int, default=2); p.add_argument('--cpu-threads', type=int, default=1)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--synthetic', action='store_true', help='Explicit analytic fixture; never real measurements')
    return p


def main(argv=None):
    global OWNED
    a = parser().parse_args(argv)
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ[name] = str(a.cpu_threads)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from v76_io import read, write, fingerprint, file_sha
    from v80_common import immutable, code_hashes
    from v80_study import bank_from_spec, confirm
    from v81_tuning import accuracy_values, develop, detector
    from v81_plot import render, diagnostics
    from device_bootstrap import server_run_lock
    for name in ('bank', 'output', 'detector_lock'):
        if getattr(a, name) is not None: setattr(a, name, getattr(a, name).expanduser().resolve())
    if min(a.runs,a.dev_runs,a.pre_rounds,a.post_rounds,a.return_rounds,a.dev_pre,a.dev_post,a.jobs,a.cpu_threads,a.shortlist)<1:
        raise ValueError('Positive budgets required')
    for value in (a.min_progress_fraction, a.min_stable_fraction, a.min_proxy_fraction, a.min_active_fraction):
        if not 0 < value <= 1: raise ValueError('Qualification fractions must be within (0,1]')
    if not 0 < a.psnr < 60 or a.delay_ms <= 0 or not 0 <= a.development_risk <= .1:
        raise ValueError('Invalid QoS or empirical development risk')
    if not 0 < a.baseline_accuracy < 1 or a.target_extra_channels < 0 or a.max_extra_channels < 1:
        raise ValueError('Invalid baseline or accuracy-influence budget')
    a.accuracies = accuracy_values(a.accuracy_grid)
    if a.baseline_accuracy not in a.accuracies: raise ValueError('Include --baseline-accuracy in --accuracy-grid')
    a.pilots = [0 if v == 'full' else int(v) for v in a.pilots.split(',')]
    a.watchdogs = list(map(int, a.watchdogs.split(',')))
    if len(set(a.pilots)) != len(a.pilots) or any(v not in (0, 16) for v in a.pilots): raise ValueError('Use full and/or16 CQIs')
    if len(set(a.watchdogs)) != len(a.watchdogs) or any(v not in (0, 2) for v in a.watchdogs): raise ValueError('Use watchdog0 and/or2')
    a.development_watchdog = 2
    if a.budget == 'smoke':
        a.runs=1; a.dev_runs=1; a.accuracies=sorted(set([a.baseline_accuracy,.78,.80]))
        a.dev_pre=min(a.dev_pre,6); a.dev_post=min(a.dev_post,12)
        a.pre_rounds=min(a.pre_rounds,8); a.post_rounds=min(a.post_rounds,16); a.return_rounds=min(a.return_rounds,8)
    if a.budget == 'extended': a.runs=max(a.runs,10); a.dev_runs=max(a.dev_runs,5)
    if a.output == a.bank or a.output.is_relative_to(a.bank) or a.bank.is_relative_to(a.output):
        raise ValueError('Output must be separate from the input measurement bank')
    with server_run_lock(a.output):
        OWNED = a.output
        if a.phase == 'plot': render(a.output); diagnostics(a.output); return 0
        spec = dict(synthetic=a.synthetic, snr=a.snr, bank=str(a.bank))
        bank = bank_from_spec(spec)
        manifest = a.bank/'manifest.json'
        source_hash = None if a.synthetic else file_sha(manifest)
        settings = dict(version='81.0', args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
                            if k not in ('phase','preflight_only')}, code=code_hashes(),
            bank_fingerprint=bank.sha256, model_digest=bank.selected, source_kind=bank.kind,
            runtime=dict(python=sys.version.split()[0],numpy=__import__('numpy').__version__),
            compute='CPU cached measurements', neural_training=False, neural_forward_passes=0,
            threshold_selection='dev_fit/dev_check only; fixed before confirmation', original_v80_bank_read_only=True)
        immutable(a.output/'settings.json', settings)
        write(dict(roles=bank.roles,ids=bank.ids), a.output/'data_roles.json')
        if not a.synthetic: write(bank.bank.manifest, a.output/'source_bank_manifest.json')
        if a.preflight_only:
            for context in bank.contexts:
                sample=bank.get(context,'c48_quality',0,0,'dev_fit',16)
                if sample['values'].shape != (750,2): raise ValueError('Wrong panel shape')
            write(dict(status='preflight_completed',compute='CPU',contexts=bank.contexts,
                accuracies=a.accuracies,neural_training=False),a.output/'run_status.json')
            print('V81_PREFLIGHT_PASSED',dict(contexts=bank.contexts,accuracy_grid=a.accuracies,output=str(a.output)),flush=True)
            return 0
        protocol = dict(version='81.0', bank_fingerprint=bank.sha256, settings_digest=fingerprint(settings),
            nominal_snr=a.snr, channel_type_only=True, code_digest=fingerprint(settings['code']),
            operating_target_is_diagnostic=True, confirmation_used_to_select_target=False)
        write(dict(status='running',phase=a.phase),a.output/'run_status.json')
        print('V81_PROTOCOL',dict(psnr=a.psnr,accuracies=a.accuracies,delay_ms=a.delay_ms,
              contexts=bank.contexts,compute='CPU, existing bank; no retraining',output=str(a.output)),flush=True)
        if a.phase in ('all','develop'):
            selection=develop(spec,bank,a,a.output/'development',protocol,lambda:STOP)
            detectors=detector(bank,a,a.output/'detector_development',protocol,lambda:STOP)
        else:
            selection=read(a.output/'selection_lock.json');detectors=read(a.output/'detector_lock.json')
        if a.phase in ('all','confirm'):
            hashes=(fingerprint(selection),fingerprint(detectors))
            result=confirm(spec,bank,selection,detectors,a,a.output/'confirm',protocol,lambda:STOP)
            if hashes != (fingerprint(read(a.output/'selection_lock.json')),fingerprint(read(a.output/'detector_lock.json'))):
                raise RuntimeError('Selection lock changed during confirmation')
            print('V81_CONFIRM_COMPLETE',result,flush=True)
        if source_hash is not None and file_sha(manifest) != source_hash: raise RuntimeError('Source bank manifest changed')
        write(dict(status='completed',phase=a.phase,threshold_status=selection['status'],
            selected_accuracy=None if not selection['choice']['selected'] else selection['choice']['selected']['accuracy'],
            neural_training=False,neural_forward_passes=0,source_bank_manifest_unchanged=True),a.output/'run_status.json')
        render(a.output)
        from audit_v81 import audit
        checked=audit(a.output)
        if checked['errors']: raise RuntimeError('V81 audit failed: '+str(checked['errors'][:3]))
        diagnostics(a.output)
    return 0


if __name__ == '__main__':
    def stop(signum, frame):
        global STOP
        if STOP: raise KeyboardInterrupt('Second interrupt')
        STOP=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    try: raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        if OWNED is not None:
            from v76_io import write
            from v81_plot import diagnostics
            write(dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error),
                traceback=traceback.format_exc()),OWNED/'run_status.json')
            diagnostics(OWNED)
        if isinstance(error,KeyboardInterrupt): raise SystemExit(130)
        raise
