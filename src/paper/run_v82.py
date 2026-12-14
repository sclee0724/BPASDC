#!/usr/bin/env python3
"""Conservative adaptive exploration with matched ablations and channel-shift tests."""
import os
from pathlib import Path
import signal
import sys
import traceback
from run_v81 import parser as accuracy_parser

STOP=False
OWNED=None


def parser():
    p=accuracy_parser();home=Path(__file__).resolve().parent
    p.description=__doc__
    p.set_defaults(output=home/'runs/v82_adaptive20_gpu1',watchdogs='2')
    p.add_argument('--source-lock',type=Path,help='Existing V81 selection_lock.json (or its run directory) from the same bank')
    p.add_argument('--retune-accuracy',action='store_true',help='Run V81 accuracy development again instead of auto-reusing its lock')
    p.add_argument('--fixed-accuracies',help='Explicit diagnostic targets; bypass data selection, e.g. .75,.78,.79')
    p.add_argument('--fixed-prior',choices=['cold','paired'],default='cold')
    p.add_argument('--fixed-length',type=float,default=.35);p.add_argument('--fixed-explore',type=float,default=.35)
    p.add_argument('--fixture-case',choices=['monotone','duplicate_heavy','near_boundary','optimistic_prior'],default='monotone')
    p.add_argument('--standard-only',action='store_true',help='Omit early and late channel-shift stress schedules')
    p.add_argument('--max-rate-regression-c',type=float,default=0.)
    p.add_argument('--mean-r-cost-tolerance',type=float,default=0.)
    return p


def main(argv=None):
    global OWNED
    a=parser().parse_args(argv)
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]=str(a.cpu_threads)
    os.environ.setdefault('MPLBACKEND','Agg')
    from v76_io import read,write,file_sha,fingerprint
    from device_bootstrap import server_run_lock
    from v80_common import immutable,code_hashes
    from v80_study import bank_from_spec
    from v81_tuning import accuracy_values,develop,detector
    from v82_study import reuse_selection,fixed_selection,develop_exploration,confirm_exploration
    from v82_plot import render,diagnostics
    for name in ('bank','output','detector_lock','source_lock'):
        if getattr(a,name) is not None:setattr(a,name,getattr(a,name).expanduser().resolve())
    for name in ('runs','dev_runs','pre_rounds','post_rounds','return_rounds','dev_pre','dev_post','jobs','cpu_threads','shortlist'):
        if getattr(a,name)<1:raise ValueError('Positive budgets required: '+name)
    if a.fixed_accuracies and (a.source_lock or a.retune_accuracy):raise ValueError('Choose fixed targets OR source lock/retuning')
    if not a.synthetic and a.fixture_case!='monotone':raise ValueError('Stress fixtures require explicit --synthetic')
    if not 0<a.fixed_length<=2 or not 0<a.fixed_explore<=1 or not 0<=a.max_rate_regression_c<=8:
        raise ValueError('Invalid exploration/profile options')
    if not 0<=a.mean_r_cost_tolerance<=.05:raise ValueError('Invalid mean query cost regression tolerance')
    a.accuracies=accuracy_values(a.accuracy_grid)
    if a.baseline_accuracy not in a.accuracies:raise ValueError('Baseline must be in accuracy-grid')
    a.pilots=[0 if x=='full' else int(x) for x in a.pilots.split(',')];a.watchdogs=list(map(int,a.watchdogs.split(',')))
    if not a.pilots or len(set(a.pilots))!=len(a.pilots) or any(v not in (0,16) for v in a.pilots):raise ValueError('Use full/16 CQIs')
    if not a.watchdogs or len(set(a.watchdogs))!=len(a.watchdogs) or any(v not in (0,2) for v in a.watchdogs):raise ValueError('Use watchdog0/2')
    a.development_watchdog=2
    if a.budget=='smoke':
        a.runs=1;a.dev_runs=1;a.dev_pre=min(a.dev_pre,8);a.dev_post=min(a.dev_post,16)
        a.pre_rounds=min(a.pre_rounds,12);a.post_rounds=min(a.post_rounds,24);a.return_rounds=min(a.return_rounds,12)
        if not a.fixed_accuracies and not a.source_lock and not a.retune_accuracy:a.fixed_accuracies='.75'
    if a.budget=='extended':a.runs=max(a.runs,10);a.dev_runs=max(a.dev_runs,5)
    if a.output==a.bank or a.output.is_relative_to(a.bank) or a.bank.is_relative_to(a.output):raise ValueError('Output must be separate from bank')
    with server_run_lock(a.output):
        OWNED=a.output
        if a.phase=='plot':render(a.output);diagnostics(a.output);return 0
        spec=dict(synthetic=a.synthetic,snr=a.snr,bank=str(a.bank))
        if a.synthetic:spec['fixture_case']=a.fixture_case
        bank=bank_from_spec(spec);manifest=a.bank/'manifest.json'
        source_hash=None if a.synthetic else file_sha(manifest)
        plan_path=a.output/'accuracy_input_plan.json'
        if plan_path.exists():existing=read(plan_path)['reused_selection']
        else:
            existing=reuse_selection(bank,a,Path(__file__).parent) if not a.fixed_accuracies else None
            immutable(plan_path,dict(reused_selection=existing,
                note='Frozen input choice, including at preflight; later V81 runs cannot silently change this output.'))
        settings=dict(version='82.0',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
                     if k not in ('phase','preflight_only')},code=code_hashes(),bank_fingerprint=bank.sha256,
            model_digest=bank.selected,source_kind=bank.kind,
            reused_accuracy_lock_digest=None if existing is None else fingerprint(existing),
            runtime=dict(python=sys.version.split()[0],numpy=__import__('numpy').__version__),
            neural_training=False,neural_forward_passes=0,compute='CPU; fixed neural measurement bank replay',
            source_bank_read_only=True,controller_has_oracle_reference=False)
        immutable(a.output/'settings.json',settings)
        write(dict(roles=bank.roles,ids=bank.ids),a.output/'data_roles.json')
        if not a.synthetic:write(bank.bank.manifest,a.output/'source_bank_manifest.json')
        if a.preflight_only:
            for ctx in bank.contexts:
                if bank.get(ctx,'c48_quality',0,0,'dev_fit',16)['values'].shape!=(750,2):raise ValueError('Bad bank schema')
            write(dict(status='preflight_completed',contexts=bank.contexts,compute='CPU'),a.output/'run_status.json')
            print('V82_PREFLIGHT_PASSED',dict(bank=str(a.bank),reuse_accuracy=existing is not None,output=str(a.output)),flush=True);return 0
        write(dict(status='running',phase=a.phase),a.output/'run_status.json')
        protocol=dict(version='82.0',bank_fingerprint=bank.sha256,settings_digest=fingerprint(settings),
            code_digest=fingerprint(settings['code']),nominal_snr=a.snr,channel_type_only=True,
            controller_has_oracle_reference=False,confirmation_used_to_select_policy=False)
        print('V82_PROTOCOL',dict(contexts=bank.contexts,synthetic=a.synthetic,fixture=a.fixture_case if a.synthetic else None,
            compute='CPU; no retraining',output=str(a.output)),flush=True)
        if a.phase in ('all','develop'):
            if a.fixed_accuracies:
                selection=fixed_selection(bank,a);immutable(a.output/'selection_lock.json',selection)
            elif existing is not None:
                selection=existing;immutable(a.output/'selection_lock.json',selection)
            else:selection=develop(spec,bank,a,a.output/'development',protocol,lambda:STOP)
            detectors=detector(bank,a,a.output/'detector_development',protocol,lambda:STOP)
            exploration=develop_exploration(spec,bank,selection,a,a.output/'exploration_development',protocol,lambda:STOP)
        else:
            selection=read(a.output/'selection_lock.json');detectors=read(a.output/'detector_lock.json')
            exploration=read(a.output/'exploration_selection_lock.json')
        if a.phase in ('all','confirm'):
            locked=tuple(map(fingerprint,(selection,detectors,exploration)))
            results=confirm_exploration(spec,selection,exploration,detectors,a,a.output/'confirm',protocol,lambda:STOP)
            if locked!=tuple(fingerprint(read(a.output/n)) for n in ('selection_lock.json','detector_lock.json','exploration_selection_lock.json')):
                raise RuntimeError('Development locks changed during confirmation')
            print('V82_CONFIRM_COMPLETE',dict(cases=len(results)),flush=True)
        if source_hash is not None and file_sha(manifest)!=source_hash:raise RuntimeError('Source manifest changed')
        write(dict(status='completed',phase=a.phase,neural_training=False,neural_forward_passes=0,
            fixture_case=a.fixture_case if a.synthetic else None,source_bank_manifest_unchanged=True),a.output/'run_status.json')
        render(a.output)
        from audit_v82 import audit
        check=audit(a.output)
        if check['errors']:raise RuntimeError('V82 audit failed: '+str(check['errors'][:3]))
        diagnostics(a.output)
    return 0


if __name__=='__main__':
    def stopping(signum,frame):
        global STOP
        if STOP:raise KeyboardInterrupt('Second stop signal')
        STOP=True
    signal.signal(signal.SIGINT,stopping);signal.signal(signal.SIGTERM,stopping)
    try:raise SystemExit(main())
    except (Exception,KeyboardInterrupt) as e:
        if OWNED is not None:
            from v76_io import write
            from v82_plot import diagnostics
            write(dict(status='interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',error=str(e),traceback=traceback.format_exc()),OWNED/'run_status.json')
            diagnostics(OWNED)
        if isinstance(e,KeyboardInterrupt):raise SystemExit(130)
        raise
