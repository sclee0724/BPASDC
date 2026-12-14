#!/usr/bin/env python3
"""Event-driven Safe BO comparison; fixed bank, unchanged slimmable model."""
import argparse
import os
from pathlib import Path
import signal
import sys
import traceback

STOP=False

def parser():
    home=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=home.parent/'v77/runs/v77_gpu2/measurement_bank')
    p.add_argument('--output',type=Path,default=home/'runs/v84_event20_gpu0')
    p.add_argument('--gpu',default='0',help='Label only: controller bank replay uses CPU, no CUDA forward')
    p.add_argument('--phase',choices=['all','develop','confirm','plot'],default='all')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--no-figures',action='store_true',help='Save traces/audits/curves; render later with --phase plot')
    p.add_argument('--accuracies',default='.75,.79',help='Fixed diagnostic targets, not automatically qualified')
    p.add_argument('--snr',type=float,default=20.)
    p.add_argument('--psnr',type=float,default=35.)
    p.add_argument('--delay-ms',type=float,default=100.)
    p.add_argument('--runs',type=int,default=5)
    p.add_argument('--dev-runs',type=int,default=3)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--cpu-threads',type=int,default=1)
    p.add_argument('--methods',default='no_reset,declared_reset,detected_reset')
    p.add_argument('--scenarios',default='all')
    p.add_argument('--cases',default='all',help='Comma separated A..E; baseline A required')
    p.add_argument('--min-information',type=float,default=.05,help='Heuristic information threshold, not an EI bound')
    p.add_argument('--radius-c',type=int,default=6,help='Local preference radius; informative global expansion is still allowed')
    p.add_argument('--detector-lock',type=Path,help='Reuse fixed V82 detector; does not retune detector')
    p.add_argument('--synthetic',action='store_true')
    p.add_argument('--fixture-case',choices=['monotone','duplicate_heavy','near_boundary','saturating','saturated_shift'],default='monotone')
    p.add_argument('--development-risk',type=float,default=.01)
    p.add_argument('--mean-r-cost-tolerance',type=float,default=0.)
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]=str(args.cpu_threads)
    os.environ.setdefault('MPLBACKEND','Agg')
    import itertools
    import statistics as st
    from v76_io import read,write,file_sha,fingerprint
    from v80_common import immutable,csvout,code_hashes,pair_for_snr
    from v80_study import bank_from_spec,execute,job
    from device_bootstrap import server_run_lock
    from v84_policy import cases as make_cases
    def cases(a):return make_cases(a,args.min_information,args.radius_c)
    from v84_results import audit,render,diagnostics,measurement_curves
    for k in ('bank','output','detector_lock'):
        v=getattr(args,k)
        if v is not None:setattr(args,k,v.expanduser().resolve())
    if min(args.runs,args.dev_runs,args.jobs,args.cpu_threads)<1:raise ValueError('Positive execution budgets required')
    if not 0<args.psnr<60 or args.delay_ms<=0:raise ValueError('Invalid QoS')
    if not 0<=args.development_risk<=.1 or not 0<=args.mean_r_cost_tolerance<=.05:raise ValueError('Invalid tolerances')
    accuracies=sorted(set(map(float,args.accuracies.split(','))))
    if not accuracies or any(not 0<a<1 for a in accuracies):raise ValueError('Acc must be fractions')
    methods=args.methods.split(',')
    if not methods or len(set(methods))!=len(methods) or set(methods)-{'no_reset','declared_reset','detected_reset'}:raise ValueError('Invalid methods')
    selected_cases=set('ABCDE') if args.cases=='all' else set(args.cases.split(','))
    if 'A' not in selected_cases or selected_cases-set('ABCDE'):raise ValueError('Include baseline A and valid case letters')
    awgn,ray=pair_for_snr(args.snr)
    streams=[('stationary_awgn',[(160,awgn)]),('stationary_rayleigh',[(160,ray)]),
        ('awgn_to_rayleigh',[(60,awgn),(100,ray)]),('channel_roundtrip',[(60,awgn),(100,ray),(60,awgn)]),
        ('early_channel_shift',[(12,awgn),(100,ray)]),('late_shift_after_pause',[(120,awgn),(100,ray)]),
        ('stationary_awgn_long',[(480,awgn)]),('stationary_rayleigh_long',[(480,ray)])]
    if args.scenarios!='all':
        names=set(args.scenarios.split(','))
        if names-{s[0] for s in streams}:raise ValueError('Unknown scenario')
        streams=[s for s in streams if s[0] in names]
    if args.min_information<0 or not 1<=args.radius_c<=48:raise ValueError('Invalid information/radius settings')
    if not args.synthetic and args.fixture_case!='monotone':raise ValueError('Fixture requires --synthetic')
    if args.output==args.bank or args.output.is_relative_to(args.bank) or args.bank.is_relative_to(args.output):raise ValueError('Separate bank/output directories')
    args.post_rounds=100;args.dev_post=100
    spec=dict(synthetic=args.synthetic,snr=args.snr,bank=str(args.bank))
    if args.synthetic:spec['fixture_case']=args.fixture_case
    candidate=dict(name='cold_fantasy_l0.35_e0.35',prior='cold',length=.35,explore_fraction=.35,acquisition='frontier',lipschitz=None)
    def plan(role):
        result=[]
        ss=streams if role=='confirm' else [s for s in streams if s[0] in ('stationary_awgn','stationary_rayleigh','awgn_to_rayleigh')]
        if not ss:raise ValueError('Include at least one development scenario')
        for a,rep,(sc,schedule) in itertools.product(accuracies,range(args.runs if role=='confirm' else args.dev_runs),ss):
            for c in cases(a):
                if c['name'][0] not in selected_cases:continue
                for method in methods if role=='confirm' else ['declared_reset']:
                    seed=(10000 if role=='confirm' else 1000 if role=='dev_check' else 0)+rep
                    j=job(candidate,[args.psnr,a,args.delay_ms],schedule,sc,args,role,seed,rep,2,16,method)
                    j.update(exploration=c,record_snapshots=role=='confirm' and rep==0,phase_budget=100)
                    result.append(j)
        return result
    with server_run_lock(args.output):
        if args.phase=='plot':audit(args.output);render(args.output);diagnostics(args.output);return 0
        bank=bank_from_spec(spec)
        detector=None
        if 'detected_reset' in methods:
            if args.synthetic:
                detector=dict(selected=[dict(pilot_n=16,qualified=True,
                    config=dict(threshold=14.,allowance=1.5,rebase_window=3,cooldown=5))],
                    scope='Fixed engineering comparator, not independently developed detector')
            else:
                from v84_lock import resolve_detector_lock
                args.detector_lock,detector,resolution=resolve_detector_lock(
                    Path(__file__).parent,bank.sha256,args.detector_lock,pilot_n=16)
                print('V84_DETECTOR_LOCK',resolution,flush=True)
                # Discovery provenance may change from auto to explicit while
                # selecting the identical path/profile. The actual lock and
                # settings below, rather than discovery metadata, are frozen.
                write(resolution,args.output/'detector_lock_resolution.json')
            immutable(args.output/'detector_lock.json',detector)
        settings=dict(version='84.0.1',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('phase','preflight_only')},
            source_kind=bank.kind,synthetic=args.synthetic,bank_fingerprint=bank.sha256,model_digest=bank.selected,
            code=code_hashes(),neural_training=False,neural_forward_passes=0,
            selection_roles=['dev_fit','dev_check'],audit_used_for_selection=False,
            targets_fixed_diagnostic=True,bank_previously_exposed=True,detector_retuned=False,
            policy_scope='Engineering extension of empirical Safe BO; no timed review in C/D/E',
            transceiver_weights_unchanged=True,finite_cached_draws=bank.draws)
        immutable(args.output/'settings.json',settings)
        immutable(args.output/'data_roles.json',dict(ids=bank.ids,roles=bank.roles))
        # Include the exact small source files in future uploaded diagnostics.
        for name,sha in settings['code'].items():
            origin=Path(__file__).parent/name;target=args.output/'source_code'/name
            if target.exists() and file_sha(target)!=sha:raise ValueError('Source snapshot changed; use a new output')
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(origin.read_bytes())
        before=None if args.synthetic else file_sha(args.bank/'manifest.json')
        if not args.synthetic:immutable(args.output/'source_bank_manifest.json',bank.bank.manifest)
        protocol=dict(version='84.0.1',settings_digest=fingerprint(settings),bank_fingerprint=bank.sha256,
            channel_type_only=True,nominal_snr=args.snr,controller_has_oracle_reference=False)
        for ctx in bank.contexts:bank.get(ctx,'c48_quality',0,0,'dev_fit',16)
        if args.preflight_only:
            write(dict(status='preflight_completed',case_names=[c['name'] for c in cases(accuracies[0]) if c['name'][0] in selected_cases],
                development_jobs=len(plan('dev_fit'))+len(plan('dev_check')),confirm_jobs=len(plan('confirm')),
                compute='CPU fixed-bank control; CUDA not used'),args.output/'run_status.json')
            print('V84_PREFLIGHT_PASSED',args.output,flush=True);return 0
        write(dict(status='running',phase=args.phase),args.output/'run_status.json')
        if args.phase in ('all','develop'):
            results=[]
            for role in ('dev_fit','dev_check'):
                jobs=plan(role)
                results+=execute(spec,jobs,args.output/role,dict(protocol,role=role,jobs=jobs),args.jobs,stop=lambda:STOP)
            evaluation=[]
            for a in accuracies:
                for c in cases(a):
                    if c['name'][0] not in selected_cases:continue
                    splits=[]
                    for role in ('dev_fit','dev_check'):
                        rr=[r for r in results if r['role']==role and r['thresholds'][1]==a and r['exploration']['name']==c['name']]
                        base=[r for r in results if r['role']==role and r['thresholds'][1]==a and r['exploration']['name']=='A_periodic']
                        bm={(r['scenario'],r['replicate']):r for r in base}
                        done=[r for r in rr if r['status']=='completed']
                        regressions=0;certified=0
                        for r in done:
                            b=bm[(r['scenario'],r['replicate'])]
                            def good(v):
                                if v['status']!='completed':return False
                                ref=bank.reference(v['schedule'][-1][1],v['thresholds'],role)
                                return v['proposal']['r']<.5 and ref['actions'][v['proposal']['action']]['certified']
                            rg,bg=good(r),good(b);certified+=rg
                            if bg and (not rg or r['proposal']['r']>b['proposal']['r']+1e-12):regressions+=1
                            if b.get('last_gap') is not None and (r.get('last_gap') is None or r['final_r']>b['final_r']+1e-12):regressions+=1
                            if b['terminal_stable'] and not r['terminal_stable']:regressions+=1
                        risk=sum(r['later_violations'] for r in done)/max(1,sum(r['rounds'] for r in done))
                        cost=st.mean(r['mean_query_r'] for r in done) if done else 1.
                        bd=[r for r in base if r['status']=='completed']
                        basecost=st.mean(r['mean_query_r'] for r in bd) if bd else 1.
                        basebad=sum(r['violations'] for r in bd)
                        bad=sum(r['violations'] for r in done)
                        qualified=(len(done)==len(rr) and bool(done) and certified>0 and regressions==0 and
                            risk<=args.development_risk and bad<=basebad and cost<=basecost+args.mean_r_cost_tolerance+1e-12)
                        splits.append(dict(role=role,qualified=qualified,completed=len(done),scheduled=len(rr),
                            later_risk=risk,violations=bad,baseline_violations=basebad,mean_r=cost,baseline_mean_r=basecost,
                            quality_regressions=regressions,lower_r_certificates=certified,
                            probes=sum(r['exploration_attempts'] for r in done)))
                    evaluation.append(dict(accuracy=a,policy=c['name'],qualified=all(s['qualified'] for s in splits),splits=splits))
            selected=[]
            for a in accuracies:
                eligible=[e for e in evaluation if e['accuracy']==a and e['policy']!='A_periodic' and e['qualified']]
                win=min(eligible,key=lambda e:(e['splits'][1]['mean_r'],e['splits'][1]['probes'],e['policy'])) if eligible else None
                selected.append(dict(accuracy=a,policy=win['policy'] if win else 'A_periodic',qualified=win is not None,
                    reason='Both DEV roles pass nonregression checks' if win else 'No eligible DEV case; retain baseline'))
            if bank.audit_reads:raise RuntimeError('Audit leaked into development')
            immutable(args.output/'case_selection_lock.json',dict(selected=selected,evaluation=evaluation,
                source_roles=['dev_fit','dev_check'],confirmation_accessed=False,audit_accessed=False))
        if args.phase in ('all','confirm'):
            lock=read(args.output/'case_selection_lock.json')
            jobs=plan('confirm')
            execute(spec,jobs,args.output/'confirm',dict(protocol,jobs=jobs,selection_digest=fingerprint(lock)),args.jobs,detector,lambda:STOP)
        if before is not None and file_sha(args.bank/'manifest.json')!=before:raise RuntimeError('Source bank manifest changed')
        write(dict(status='completed',phase=args.phase,neural_training=False,neural_forward_passes=0,
            source_bank_manifest_unchanged=True),args.output/'run_status.json')
        audit(args.output)
        if args.phase in ('all','confirm'):
            measurement_curves(bank,args.output)
            if not args.no_figures:render(args.output)
        diagnostics(args.output)
        print('V84_COMPLETED',args.output,flush=True)
    return 0

def handle_stop(*_):
    global STOP
    STOP=True

if __name__=='__main__':
    signal.signal(signal.SIGINT,handle_stop)
    if hasattr(signal,'SIGTERM'):signal.signal(signal.SIGTERM,handle_stop)
    try:raise SystemExit(main())
    except Exception:
        traceback.print_exc();raise
