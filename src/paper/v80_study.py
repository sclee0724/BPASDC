"""Development screening/checking, locked matched confirmation, resumable jobs."""
import collections
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import itertools
import json
from pathlib import Path
import statistics as st
import numpy as np
from v76_io import read,write,fingerprint
from v80_common import immutable,csvout,schedules,context_at,candidates
from v80_bank import BankView,SyntheticRawBank
from v80_detector import EvidenceDetector
from v79_detector import detection_metrics
from v80_trace import run_trace

_VIEW=None
_VIEW_KEY=None


def bank_from_spec(spec):
    global _VIEW,_VIEW_KEY
    key=fingerprint(spec)
    if _VIEW_KEY!=key:
        if spec['synthetic'] and spec.get('fixture_case'):
            from v84_fixtures import fixture
            _VIEW=fixture(spec['snr'],spec['fixture_case']);_VIEW_KEY=key
            return _VIEW
        if spec['synthetic']:raw=SyntheticRawBank(spec['snr'])
        else:
            from lab_bank import FreshBank
            raw=FreshBank(spec['bank'])
            import re
            if raw.spec.get('synthetic_fixture') or raw.spec.get('canonical_test_images_used') is not False:
                raise ValueError('Research bank must contain held-out validation measurements, not a fixture or canonical test bank')
            if not re.fullmatch('[0-9a-f]{64}',raw.selected):
                raise ValueError('Research bank requires a verified neural model digest')
        _VIEW=BankView(raw,spec['snr']);_VIEW_KEY=key
    return _VIEW


def _work(payload):
    bank_spec,job,target,detector_lock=payload
    target=Path(target);summary_path=target/'summary.json'
    if summary_path.exists():return read(summary_path)
    bank=bank_from_spec(bank_spec);audit_before=bank.audit_reads
    trace=run_trace(bank,job,detector_lock,
        checkpoint=lambda state:write(state,target/'partial.json'))
    summary=dict(trace['summary'],trace_id=fingerprint(job)[:16])
    expected=int(job['role']=='confirm' and summary['status']=='completed' and summary['proposal']['action'] is not None)
    if bank.audit_reads-audit_before!=expected:raise RuntimeError('Unexpected audit access count')
    csvout(trace['rows'],target/'rounds.csv')
    if trace['snapshots']:write(trace['snapshots'],target/'posterior_snapshots.json')
    write(summary,summary_path)
    return summary


def execute(bank_spec,jobs,root,protocol,jobs_count=1,detector_lock=None,stop=lambda:False):
    root=Path(root);immutable(root/'protocol.json',protocol)
    results=[];payloads=[]
    for job in jobs:
        target=root/'traces'/fingerprint(job)[:16]
        payloads.append((bank_spec,job,str(target),detector_lock))
    def keep(result):
        results.append(result)
        if len(results)%8==0 or len(results)==len(jobs):
            ordered=sorted(results,key=lambda r:r['trace_id'])
            csvout(ordered,root/'all_results.csv')
            print('V80_STUDY',root.name,len(results),'/',len(jobs),result['status'],flush=True)
    if jobs_count==1:
        for payload in payloads:
            if stop():raise KeyboardInterrupt('Completed traces are resumable; partial trace replays from start')
            keep(_work(payload))
    else:
        # Only bounded read-only jobs are submitted. Each worker owns one trace
        # directory; only the parent writes the shared aggregate CSV.
        with ProcessPoolExecutor(max_workers=jobs_count) as pool:
            it=iter(payloads);pending={}
            for _ in range(min(jobs_count,len(payloads))):
                payload=next(it);pending[pool.submit(_work,payload)]=payload
            while pending:
                done,_=wait(pending,timeout=.5,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future);keep(future.result())
                    if not stop():
                        payload=next(it,None)
                        if payload is not None:pending[pool.submit(_work,payload)]=payload
                if stop() and not pending:raise KeyboardInterrupt('All in-flight traces saved before stopping')
    results.sort(key=lambda r:r['trace_id'])
    csvout(results,root/'all_results.csv')
    return results


def job(candidate,thresholds,schedule,scenario,args,role,seed,replicate,watchdog,pilot_n,method):
    return dict(candidate=candidate,thresholds=thresholds,schedule=schedule,scenario=scenario,
        snr=args.snr,role=role,seed=seed,replicate=replicate,watchdog=watchdog,pilot_n=pilot_n,
        method=method,phase_budget=args.dev_post if role.startswith('dev_') else args.post_rounds,
        record_snapshots=role=='confirm' and replicate==0 and pilot_n==16)


def ranking(rows,risk_budget):
    done=[r for r in rows if r['status']=='completed']
    phases=[p for r in done for p in r['phases']]
    rounds=sum(r['rounds'] for r in done)
    risk=sum(r['later_violations'] for r in done)/max(1,rounds)
    stable=sum(p['stable_last_window'] for p in phases)/max(1,len(phases))
    mean_r=st.mean(r['mean_query_r'] for r in done) if done else 1.
    qualified=len(done)==len(rows) and risk<=risk_budget
    # Eligibility is checked before R. Raw total violations remain in reports.
    score=(len(rows)-len(done),max(0.,risk-risk_budget),-stable,mean_r,risk)
    return dict(qualified=qualified,completed=len(done),scheduled=len(rows),later_violation_rate=risk,
                stable_phase_fraction=stable,mean_query_r=mean_r,
                raw_violations=sum(r['violations'] for r in done),score=score)


def develop(bank_spec,bank,args,root,base_protocol,stop=lambda:False):
    root=Path(root);qos=args.qos;profiles=candidates(args.budget)
    streams=schedules(args.snr,args.dev_pre,args.dev_post,development=True)
    jobs=[]
    for candidate,threshold,watchdog,replicate,(scenario,schedule) in itertools.product(
            profiles,qos,[args.development_watchdog],range(args.dev_runs),streams):
        jobs.append(job(candidate,threshold,schedule,scenario,args,'dev_fit',replicate,replicate,watchdog,0,'declared_reset'))
    protocol=dict(base_protocol,phase='development_screen',jobs=jobs,role='dev_fit',
                  audit_or_confirmation_used=False)
    screen=execute(bank_spec,jobs,root/'screen',protocol,args.jobs,stop=stop)
    groups=collections.defaultdict(list)
    for row in screen:groups[(tuple(row['thresholds']),row['watchdog'],row['candidate']['prior'],row['candidate']['name'])].append(row)
    screened=[];shortlist={}
    for (threshold,watchdog,prior,name),rr in groups.items():
        result=ranking(rr,args.development_risk)
        screened.append(dict(thresholds=list(threshold),watchdog=watchdog,prior=prior,name=name,
                             candidate=rr[0]['candidate'],**result))
    for threshold,watchdog,prior in itertools.product(qos,[args.development_watchdog],('cold','paired')):
        eligible=[r for r in screened if r['thresholds']==threshold and r['watchdog']==watchdog and r['prior']==prior]
        shortlist[(tuple(threshold),watchdog,prior)]=sorted(eligible,key=lambda r:(r['score'],r['name']))[:2]
    write(screened,root/'screen_ranking.json')
    check_jobs=[]
    for (threshold,watchdog,prior),rr in shortlist.items():
        for selected,replicate,(scenario,schedule) in itertools.product(rr,range(args.dev_runs),streams):
            check_jobs.append(job(selected['candidate'],list(threshold),schedule,scenario,args,'dev_check',
                                 1000+replicate,replicate,watchdog,0,'declared_reset'))
    checked=execute(bank_spec,check_jobs,root/'check',dict(base_protocol,phase='development_check',
        jobs=check_jobs,role='dev_check',screen_digest=fingerprint(screened),audit_or_confirmation_used=False),args.jobs,stop=stop)
    grouped=collections.defaultdict(list)
    for r in checked:grouped[(tuple(r['thresholds']),r['watchdog'],r['candidate']['prior'],r['candidate']['name'])].append(r)
    validation=[]
    for (threshold,watchdog,prior,name),rr in grouped.items():
        validation.append(dict(thresholds=list(threshold),watchdog=watchdog,prior=prior,name=name,
                               candidate=rr[0]['candidate'],**ranking(rr,args.development_risk)))
    selected=[]
    for threshold,watchdog,prior in itertools.product(qos,[args.development_watchdog],('cold','paired')):
        eligible=[r for r in validation if r['thresholds']==threshold and r['watchdog']==watchdog and r['prior']==prior]
        selected.append(min(eligible,key=lambda r:(r['score'],r['name'])))
    lock=dict(version='80.0',bank_fingerprint=bank.sha256,nominal_snr=args.snr,selected=selected,
        candidates=profiles,screening=screened,validation=validation,
        fit_role='dev_fit',selection_role='dev_check',audit_accessed=False,confirmation_accessed=False,
        ranking='guard coverage -> risk excess -> stable phase coverage -> cumulative query R -> residual risk',
        risk_budget=args.development_risk,
        risk_note='Later violations exclude first changed exposure only for ranking; all raw violations are reported.',
        development_watchdog=args.development_watchdog,
        qualification_note='If no setting meets development criteria, retain and mark the best available as unqualified; no safety claim. The other watchdog is a matched ablation, not separately retuned.')
    immutable(root.parent/'selection_lock.json',lock)
    print('V80_SELECTION',[(r['thresholds'],r['watchdog'],r['prior'],r['name'],r['qualified']) for r in selected],flush=True)
    return lock


def develop_detector(bank,args,root,base_protocol,stop=lambda:False):
    root=Path(root)
    configs=[dict(threshold=h,allowance=a,rebase_window=w,cooldown=5)
             for h,a,w in itertools.product((3.,6.,10.,14.),(1.,1.5,2.),(3,5))]
    if args.budget=='smoke':configs=[dict(threshold=6.,allowance=1.5,rebase_window=3,cooldown=5)]
    streams=schedules(args.snr,args.dev_pre,args.dev_post,args.dev_pre)
    jobs=[dict(config=config,pilot_n=pilot,replicate=rep,seed=2000+rep,scenario=scenario,schedule=schedule)
          for config,pilot,rep,(scenario,schedule) in itertools.product(configs,args.pilots,range(args.dev_runs),streams)]
    immutable(root/'protocol.json',dict(base_protocol,phase='detector_development',jobs=jobs,
        observation_role='dev_fit',feature_role='calibration',qos_metrics_used=False,
        exact_pilot_subset_identity=True,duplicate_evidence_accumulated=False))
    feature=bank.pilot_features();results=[]
    for i,j in enumerate(jobs):
        if stop():raise KeyboardInterrupt('Detector traces saved')
        ident=fingerprint(j)[:16];path=root/'traces'/ident/'summary.json'
        if path.exists():result=read(path)
        else:
            first=j['schedule'][0][1]
            seed=[bank.get(first,'c48_quality',t,j['seed'],'dev_fit',j['pilot_n']) for t in (-3,-2,-1)]
            detector=EvidenceDetector(j['config'],feature);detector.initialize(seed)
            alarms=[];log=[]
            for t in range(sum(n for n,c in j['schedule'])):
                # Channel label is read only by measurement retrieval.
                sample=bank.get(context_at(j['schedule'],t),'c48_quality',t,j['seed'],'dev_fit',j['pilot_n'])
                event=detector.update(sample,t)
                if event['alarm']:alarms.append(t+1)
                log.append(dict(round=t+1,**event))
            result=dict(j,**detection_metrics(alarms,j['schedule']),trace_id=ident)
            write(result,path)
            if j['replicate']==0:csvout(log,path.parent/'rounds.csv')
        results.append(result)
        if (i+1)%48==0 or i+1==len(jobs):
            csvout(results,root/'all_results.csv');print('V80_DETECTOR',i+1,'/',len(jobs),flush=True)
    chosen=[];scores=[]
    for pilot,config in itertools.product(args.pilots,configs):
        rr=[r for r in results if r['pilot_n']==pilot and r['config']==config]
        shams=[r for r in rr if r['scenario'].startswith('stationary_')]
        shifted=[r for r in rr if not r['scenario'].startswith('stationary_')]
        delays=[d for r in shifted for d in r['matched_delays'] if d is not None]
        misses=sum(r['missed_changes'] for r in shifted);extra=sum(r['extra_alarms'] for r in shifted)
        false=sum(r['alarm_count'] for r in shams);rate=false/max(1,sum(r['rounds'] for r in shams))
        qualified=misses==0 and extra==0 and rate<=.001
        scores.append(dict(pilot_n=pilot,config=config,missed=misses,extra=extra,sham_alarms=false,
            sham_rate=rate,p95_delay=float(np.quantile(delays,.95)) if delays else 999.,qualified=qualified))
    for pilot in args.pilots:
        chosen.append(min((r for r in scores if r['pilot_n']==pilot),
                          key=lambda r:(not r['qualified'],r['missed'],r['sham_alarms'],r['extra'],r['p95_delay'],
                                        -r['config']['threshold'])))
    lock=dict(version='80.0',bank_fingerprint=bank.sha256,selected=chosen,candidates=scores,
              feature_role='calibration',fit_role='dev_fit',audit_or_confirmation_used=False,
              unqualified_policy='detected-reset guard only; declared-reset comparator unaffected')
    immutable(root.parent/'detector_lock.json',lock)
    return lock


def confirm(bank_spec,bank,selection,detectors,args,root,base_protocol,stop=lambda:False):
    root=Path(root);jobs=[]
    streams=schedules(args.snr,args.pre_rounds,args.post_rounds,args.return_rounds)
    for selected,(scenario,schedule),rep,pilot,method,watchdog in itertools.product(selection['selected'],streams,
                    range(args.runs),args.pilots,('no_reset','declared_reset','detected_reset'),args.watchdogs):
        j=job(selected['candidate'],selected['thresholds'],schedule,scenario,args,'confirm',
              10000+rep,rep,watchdog,pilot,method)
        j['development_qualified']=selected['qualified'] if watchdog==selected['watchdog'] else None
        j['development_watchdog']=selected['watchdog'];jobs.append(j)
    protocol=dict(base_protocol,phase='confirmation',jobs=jobs,role='confirm',
        selection_digest=fingerprint(selection),detector_digest=fingerprint(detectors),
        audit_used_to_choose_settings=False,one_final_audit_per_completed_policy=True,
        final_policy='direct GP beta3.8 -> one audit beta3.2 -> pass or abstain; no post-audit candidate switch')
    results=execute(bank_spec,jobs,root,protocol,args.jobs,detectors,stop)
    complete=[r for r in results if r['status']=='completed']
    summary=dict(scheduled=len(results),completed=len(complete),guard_infeasible=len(results)-len(complete),
        recommendation_statuses=dict(collections.Counter(r['recommendation_status'] for r in results)),
        raw_violations=sum(r['violations'] for r in complete),
        nominal_snr_constant=True,source_kind=bank.kind,neural_training=False,
        note='Controller runs reuse the fixed cohort and finite cached draws; not independent neural trainings.')
    write(summary,root/'suite_summary.json');return summary
