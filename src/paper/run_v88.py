#!/usr/bin/env python3
"""Harder fixed-SNR channel-type experiments without retraining or curve shaping."""
import argparse,os,subprocess,sys
from pathlib import Path


def parser():
    home=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','measure','screen','control','plot'],default='all')
    p.add_argument('--bank',type=Path,default=home.parent/'v77/runs/v77_gpu2/measurement_bank')
    p.add_argument('--output',type=Path,default=home/'runs/v88_stress_gpu0')
    p.add_argument('--snrs',default='20,15,10',help='One fixed nominal SNR per trace; add 5 explicitly for an extra stress level')
    p.add_argument('--gpu',default='0');p.add_argument('--runs',type=int,default=5);p.add_argument('--dev-runs',type=int,default=3)
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--cpu-threads',type=int,default=1)
    p.add_argument('--delay-ms',type=float,default=100.)
    p.add_argument('--profiles',default='all')
    p.add_argument('--scenarios',default='stationary_awgn,stationary_rayleigh,awgn_to_rayleigh,channel_roundtrip')
    p.add_argument('--data',type=Path,default=Path('/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz'))
    p.add_argument('--cache-root',type=Path,default=home.parent/'v6/data/cifar100')
    p.add_argument('--synthetic',action='store_true');p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--no-figures',action='store_true')
    return p


def main(argv=None):
    a=parser().parse_args(argv);home=Path(__file__).resolve().parent
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]=str(a.cpu_threads)
    os.environ.setdefault('MPLBACKEND','Agg')
    from v76_io import read,write,file_sha,fingerprint
    from v80_common import immutable,pair_for_snr,code_hashes,csvout
    from device_bootstrap import server_run_lock
    from v88_bank import load_bank,context_view,synthetic_view
    from v80_bank import BankView
    from v88_screen import PROFILES,screen
    from v88_detector import develop
    for key in ('bank','output','data','cache_root'):setattr(a,key,getattr(a,key).expanduser().resolve())
    if min(a.runs,a.dev_runs,a.jobs,a.cpu_threads)<1 or a.delay_ms<=0:raise ValueError('Positive budgets required')
    snrs=sorted(set(float(x) for x in a.snrs.split(',')),reverse=True)
    if not snrs or any(not -10<=x<=30 for x in snrs):raise ValueError('Invalid SNR list')
    profiles=PROFILES if a.profiles=='all' else [v for v in PROFILES if v[0] in a.profiles.split(',')]
    if not profiles or a.profiles!='all' and set(a.profiles.split(','))!={p[0] for p in profiles}:raise ValueError('Unknown QoS profile')
    if a.output==a.bank or a.output.is_relative_to(a.bank) or a.bank.is_relative_to(a.output):raise ValueError('Separate original bank and output')
    if a.output==home or a.output.is_relative_to(home) and a.output.relative_to(home).parts[0]!='runs':
        raise ValueError('Use package/runs/... or a location outside package code')
    with server_run_lock(a.output):
        if a.phase=='plot':
            from v88_results import collect
            collect(a.output,figures=not a.no_figures);return 0
        settings=dict(version='88.0',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('phase','preflight_only')},
            snrs=snrs,profiles=profiles,code=code_hashes(),neural_training=False,
            control='V87 local no-reset and detected-reset unchanged',
            case_selection='All prespecified cases retained including infeasible/abstention outcomes',
            scientific_scope='Channel type changes at fixed nominal SNR within each trace; compare different SNR experiments separately')
        immutable(a.output/'suite_settings.json',settings)
        if a.synthetic:
            reference=None;missing=[];before=None
        else:
            reference=load_bank(a.bank)
            before=file_sha(a.bank/'manifest.json')
            if reference.spec.get('canonical_test_images_used') is not False:raise ValueError('Held-out validation bank required')
            requested=[ctx for snr in snrs for ctx in pair_for_snr(snr)]
            missing=[c for c in requested if c not in reference.contexts]
            write(dict(model_digest=reference.selected,bank_fingerprint=reference.sha256,
                manifest_sha256=before,missing_contexts=missing),a.output/'reference_provenance.json')
        measure_root=a.output/'measurements';extra=measure_root/'measurement_bank'
        command=[sys.executable,str(home/'measure_v88.py'),'--reference-bank',str(a.bank),'--output',str(measure_root),
            '--contexts',','.join(missing),'--gpu',a.gpu,'--data',str(a.data),'--cache-root',str(a.cache_root),
            '--cpu-threads',str(max(1,a.cpu_threads))]
        complete=False
        if missing and (extra/'manifest.json').exists():
            m=read(extra/'manifest.json')
            complete=bool(m.get('complete') and m['spec'].get('reference_bank_manifest_sha256')==before and
                m['spec']['contexts']==missing and m['spec']['model_digest']==reference.selected)
            if m.get('complete') and not complete:raise ValueError('Additional bank provenance changed; use a fresh output')
        print('V88_PLAN',dict(snrs=snrs,profiles=[p[0] for p in profiles],missing_measured_contexts=missing,
            new_neural_measurement_required=bool(missing and not complete),training=False,gpu=a.gpu),flush=True)
        if a.preflight_only:
            if missing and not complete:subprocess.run(command+['--preflight-only'],check=True)
            write(dict(status='preflight_completed',missing_contexts=missing,already_measured=complete,
                studies=len(snrs)*len(profiles),new_neural_training=False),a.output/'suite_status.json')
            print('V88_PREFLIGHT_PASSED',a.output,flush=True);return 0
        if missing and not complete:
            if a.phase not in ('all','measure'):
                raise FileNotFoundError('Missing actual measured Rayleigh/AWGN contexts. Run --phase measure or --phase all first: '+','.join(missing))
            subprocess.run(command,check=True)
        if a.phase=='measure':
            write(dict(status='measurements_completed',neural_training=False),a.output/'suite_status.json');return 0
        cases=[];screen_rows=[]
        for snr in snrs:
            tag=f'snr{snr:g}'
            if a.synthetic:bank=synthetic_view(snr);bank_path=a.bank
            else:
                paths=[a.bank]+([extra] if missing else [])
                bank_path=context_view(paths,list(pair_for_snr(snr)),a.output/'context_views'/tag)
                bank=BankView(load_bank(bank_path),snr)
            detector_path=a.output/'detectors'/tag/'detector_lock.json'
            if detector_path.exists():
                detector=read(detector_path)
                if detector['bank_fingerprint']!=bank.sha256:raise ValueError('Detector belongs to a different measured bank')
            else:
                bundled=read(home/'reference_inputs/v82_detector_lock.json')
                if not a.synthetic and bundled['bank_fingerprint']==bank.sha256:detector=dict(bundled,reused_frozen_reference=True)
                else:detector=develop(bank,a.dev_runs)
                immutable(detector_path,detector)
            for name,p,acc in profiles:
                ident=f'{tag}_{name}';out=a.output/'studies'/ident
                diag=screen(bank,p,acc,a.delay_ms)
                row=dict(case=ident,snr=snr,profile=name,psnr=p,accuracy=acc,
                    detector_qualified=detector['selected'][0]['qualified'],**diag)
                screen_rows.append(row)
                cases.append(dict(case=ident,snr=snr,profile=name,psnr=p,accuracy=acc,output=str(out),bank=str(bank_path),
                    synthetic=a.synthetic,detector_lock=str(detector_path)))
        immutable(a.output/'case_plan.json',cases);write(screen_rows,a.output/'DEV_difficulty.json')
        csvout(screen_rows,a.output/'DEV_difficulty.csv')
        ranked=sorted([r for r in screen_rows if r['meaningful_recoverable_challenge']],key=lambda r:-r['heuristic_difficulty'])
        write(dict(cases=[r['case'] for r in ranked],source='DEV only',all_cases_still_run=True,
            note='Descriptive difficult-but-recoverable cases; never choose thresholds or hide confirmation cases'),a.output/'DEV_challenge_ranking.json')
        if a.phase=='screen':return 0
        for case in cases:
            cmd=[sys.executable,str(home/'run_v87.py'),'--bank',case['bank'],'--output',case['output'],
                '--snr',str(case['snr']),'--psnr',str(case['psnr']),'--accuracies',str(case['accuracy']),
                '--delay-ms',str(a.delay_ms),'--runs',str(a.runs),'--dev-runs',str(a.dev_runs),'--jobs',str(a.jobs),
                '--cpu-threads',str(a.cpu_threads),'--gpu',a.gpu,'--scenarios',a.scenarios,
                '--detector-lock',case['detector_lock'],'--no-figures']
            if a.synthetic:cmd+=['--synthetic','--fixture-case','v88_stress']
            print('V88_CASE',case['case'],flush=True);subprocess.run(cmd,check=True)
        if before is not None and file_sha(a.bank/'manifest.json')!=before:raise RuntimeError('Original bank changed')
        from v88_results import collect,diagnostics
        collect(a.output,figures=not a.no_figures,archive=False)
        write(dict(status='completed',studies=len(cases),neural_training=False,
            new_contexts_measured=missing,reference_bank_unchanged=True),a.output/'suite_status.json')
        diagnostics(a.output)
        print('V88_COMPLETED',a.output,flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
