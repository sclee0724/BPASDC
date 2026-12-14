"""Matched development/confirmation for exploration control, never selecting on audit."""
import copy
import itertools
from pathlib import Path
import statistics as st
from v76_io import read,write,fingerprint,file_sha
from v80_common import immutable,csvout,schedules
from v80_study import execute,job
from v81_tuning import development_grid
from v82_policy import configurations


def fixed_selection(bank,args):
    from v81_tuning import accuracy_values
    accuracies=accuracy_values(args.fixed_accuracies)
    if args.baseline_accuracy not in accuracies:raise ValueError('Fixed diagnostic targets must include baseline accuracy')
    candidate=dict(name=f'{args.fixed_prior}_fantasy_l{args.fixed_length:g}_e{args.fixed_explore:g}',
        prior=args.fixed_prior,length=args.fixed_length,explore_fraction=args.fixed_explore,
        acquisition='frontier',lipschitz=None)
    return dict(version='82-fixed-diagnostic',status='fixed_diagnostic',choice=dict(selected=None,reason='Explicit fixed targets, not data-selected.'),
        bank_fingerprint=bank.sha256,nominal_snr=args.snr,matched_profile=candidate,
        selected=[dict(thresholds=[args.psnr,a,args.delay_ms],candidate=candidate,name=candidate['name'],
            prior=candidate['prior'],watchdog=2,qualified=False,role='fixed_diagnostic') for a in accuracies],
        confirmation_accessed=False,audit_accessed=False,validation=[],screening=[],frontiers=[],
        source='explicit --fixed-accuracies',target_is_model_specific_diagnostic=True)


def reuse_selection(bank,args,home):
    path=args.source_lock
    if path is None and not args.fixed_accuracies and not args.retune_accuracy:
        candidates=sorted((Path(home).parent/'v81/runs').glob('*/selection_lock.json'))
        candidates.sort(key=lambda p:p.stat().st_mtime_ns,reverse=True)
        for p in candidates:
            v=read(p)
            if v.get('bank_fingerprint')==bank.sha256 and v.get('version')=='81.0':path=p;break
    if path is None:return None
    path=Path(path);path=path/'selection_lock.json' if path.is_dir() else path
    v=read(path)
    if v.get('version')!='81.0' or v['bank_fingerprint']!=bank.sha256:
        raise ValueError('Reuse requires a V81 lock from this exact measured bank')
    if any(s['thresholds'][0]!=args.psnr or s['thresholds'][2]!=args.delay_ms for s in v['selected']):
        raise ValueError('Reused PSNR/delay differs; use matching options or --retune-accuracy')
    out=copy.deepcopy(v)
    out['reuse_provenance']=dict(path=str(path.resolve()),sha256=file_sha(path),
        confirmation_used_for_new_exploration_selection=False,previous_research_exposure_possible=True)
    print('V82_REUSED_ACCURACY_LOCK',out['reuse_provenance'],flush=True)
    return out


def streams(args,development=False,validation=False):
    short=development and not validation
    out=schedules(args.snr,args.dev_pre if short else args.pre_rounds,
        args.dev_post if short else args.post_rounds,
        args.return_rounds,development=development)
    if not development and not args.standard_only:
        a,r=out[2][1][0][1],out[2][1][1][1]
        out += [('early_channel_shift',[(min(12,args.pre_rounds),a),(args.post_rounds,r)]),
                ('late_shift_after_pause',[(max(120,args.pre_rounds),a),(args.post_rounds,r)])]
    return out


def score(results,baseline,lookup,args):
    bmap={(r['scenario'],r['replicate']):r for r in baseline}
    done=[r for r in results if r['status']=='completed']
    covered=len(done)==len(results) and bool(results)
    risk=sum(r['later_violations'] for r in done)/max(1,sum(r['rounds'] for r in done))
    stable=sum(r['terminal_stable'] for r in done)/max(1,len(results))
    regressions=0;certified_lower=0;compared=0
    for r in done:
        base=bmap[(r['scenario'],r['replicate'])]
        def cert_lower(v):
            if v['status']!='completed':return False
            key=v['proposal']['action'];q=v['thresholds']
            item=lookup.get((v['role'],v['schedule'][-1][1],key))
            return bool(item and v['proposal']['r']<.5-1e-12 and item['lower'][0]>=q[0]
                and item['lower'][1]>=q[1] and item['latency_upper']<=q[2])
        good=cert_lower(r);bgood=cert_lower(base);certified_lower+=good
        compared+=int(bgood)
        if bgood and (not good or r['proposal']['r']>base['proposal']['r']+args.max_rate_regression_c/96+1e-12):regressions+=1
        if base.get('last_gap') is not None and (r.get('last_gap') is None or
                r['final_r']>base['final_r']+args.max_rate_regression_c/96+1e-12):regressions+=1
        if base['terminal_stable'] and not r['terminal_stable']:regressions+=1
    mean_r=st.mean(r['mean_query_r'] for r in done) if done else 1.
    base_done=[r for r in baseline if r['status']=='completed']
    base_cost=st.mean(r['mean_query_r'] for r in base_done) if base_done else 1.
    cost_excess=max(0.,mean_r-base_cost-args.mean_r_cost_tolerance)
    qualified=covered and risk<=args.development_risk and regressions==0 and certified_lower>0 and cost_excess<=1e-12
    probes=sum(r['exploration_attempts'] for r in done)
    rank=[len(results)-len(done),max(0.,risk-args.development_risk),regressions,
          int(certified_lower==0),cost_excess,mean_r,probes,risk]
    return dict(qualified=qualified,status='qualified_non_regressing' if qualified else 'best_available_unqualified',
        completed=len(done),scheduled=len(results),later_violation_rate=risk,terminal_stable_fraction=stable,
        reference_baseline_comparisons=compared,quality_regressions=regressions,
        own_development_lower_r_certificates=certified_lower,mean_query_r=mean_r,
        periodic_baseline_mean_query_r=base_cost,mean_r_cost_excess=cost_excess,
        exploration_attempts=probes,duplicate_probes=sum(r['duplicate_exploration_attempts'] for r in done),
        paused_rounds=sum(r['paused_rounds'] for r in done),rank=rank,
        scoring_scope='DEV only; finite-grid reference is evaluator-only and is never passed to the controller')


def develop_exploration(spec,bank,selection,args,root,protocol,stop=lambda:False):
    root=Path(root)
    # This lookup scores DEV terminal proposals; no audit/confirm data are read.
    cloned=copy.copy(args);cloned.accuracies=sorted({s['thresholds'][1] for s in selection['selected']})
    _,lookup,_=development_grid(bank,cloned,root,stop)
    configs=configurations(args.budget)
    jobs=[]
    for selected,c,rep,(sc,schedule) in itertools.product(selection['selected'],configs,range(args.dev_runs),streams(args,True)):
        j=job(selected['candidate'],selected['thresholds'],schedule,sc,args,'dev_fit',rep,rep,2,16,'declared_reset')
        j['phase_budget']=args.post_rounds
        j['exploration']=c;jobs.append(j)
    results=execute(spec,jobs,root/'screen',dict(protocol,phase='exploration_screen',jobs=jobs),args.jobs,stop=stop)
    ranked=[];shortlist=[]
    for selected in selection['selected']:
        q=selected['thresholds'];base=[r for r in results if r['thresholds']==q and r['exploration']['kind']=='periodic']
        for c in configs:
            rr=[r for r in results if r['thresholds']==q and r['exploration']==c]
            ranked.append(dict(thresholds=q,exploration=c,**score(rr,base,lookup,args)))
        candidates=[r for r in ranked if r['thresholds']==q and r['exploration']['kind']=='adaptive']
        shortlist += [dict(thresholds=q,exploration=configs[0])] + sorted(candidates,key=lambda r:(not r['qualified'],r['rank'],r['exploration']['name']))[:2]
    write(ranked,root/'screen_ranking.json');csvout(ranked,root/'screen_ranking.csv')
    jobs=[]
    for s,rep,(sc,schedule) in itertools.product(shortlist,range(args.dev_runs),streams(args,True,validation=True)):
        selected=next(v for v in selection['selected'] if v['thresholds']==s['thresholds'])
        j=job(selected['candidate'],s['thresholds'],schedule,sc,args,'dev_check',1000+rep,rep,2,16,'declared_reset')
        j['phase_budget']=args.post_rounds
        j['exploration']=s['exploration'];jobs.append(j)
    checked=execute(spec,jobs,root/'check',dict(protocol,phase='exploration_check',jobs=jobs,
        screen_digest=fingerprint(ranked)),args.jobs,stop=stop)
    validation=[];chosen=[]
    for selected in selection['selected']:
        q=selected['thresholds'];base=[r for r in checked if r['thresholds']==q and r['exploration']['kind']=='periodic']
        for s in [s for s in shortlist if s['thresholds']==q]:
            rr=[r for r in checked if r['thresholds']==q and r['exploration']==s['exploration']]
            validation.append(dict(thresholds=q,exploration=s['exploration'],**score(rr,base,lookup,args)))
        candidates=[r for r in validation if r['thresholds']==q and r['exploration']['kind']=='adaptive']
        best=min(candidates,key=lambda r:(not r['qualified'],r['rank'],r['exploration']['name']))
        chosen.append(dict(thresholds=q,exploration=best['exploration'],qualified=best['qualified'],
            validation=best,recommended_exploration=best['exploration'] if best['qualified'] else configs[0],
            recommendation='adaptive' if best['qualified'] else 'retain_periodic_until_real_validation'))
    if bank.audit_reads:raise RuntimeError('Audit leaked into exploration development')
    lock=dict(version='82.0',bank_fingerprint=bank.sha256,selected=chosen,candidates=configs,
        screening=ranked,validation=validation,selection_roles=['dev_fit','dev_check'],
        confirmation_accessed=False,audit_accessed=False,max_rate_regression_c=args.max_rate_regression_c,
        mean_r_cost_tolerance=args.mean_r_cost_tolerance,validation_horizon_matches_confirmation=True,
        deployment_note='All variants are confirmed; unqualified adaptive is diagnostic only. Never select a winner from confirmation to rewrite this lock.')
    immutable(root.parent/'exploration_selection_lock.json',lock)
    csvout(validation,root/'validation_ranking.csv')
    print('V82_EXPLORATION_SELECTION',[(s['thresholds'],s['exploration']['name'],s['qualified']) for s in chosen],flush=True)
    return lock


def confirm_exploration(spec,selection,exploration,detectors,args,root,protocol,stop=lambda:False):
    jobs=[];fixed=configurations('smoke')[:3]
    for selected in selection['selected']:
        chosen=next(r for r in exploration['selected'] if r['thresholds']==selected['thresholds'])
        adaptive=chosen['exploration'];hold=dict(adaptive,name=adaptive['name']+'_guard_hold',latch_guard=True)
        policies=[*fixed,adaptive,hold]
        for c,rep,(sc,schedule),method,w,pilot in itertools.product(policies,range(args.runs),streams(args),
                  ('no_reset','declared_reset','detected_reset'),args.watchdogs,args.pilots):
            j=job(selected['candidate'],selected['thresholds'],schedule,sc,args,'confirm',10000+rep,rep,w,pilot,method)
            j.update(exploration=c,development_qualified=chosen['qualified'],development_watchdog=2)
            jobs.append(j)
    p=dict(protocol,phase='confirmation',jobs=jobs,selection_digest=fingerprint(selection),
        exploration_selection_digest=fingerprint(exploration),detector_digest=fingerprint(detectors),
        audit_used_to_select_policy=False,one_final_audit_per_completed_policy=True)
    results=execute(spec,jobs,root,p,args.jobs,detectors,stop)
    write(dict(scheduled=len(results),completed=sum(r['status']=='completed' for r in results),
        source_scope='closed-loop finite-bank replay; not independent neural trainings'),Path(root)/'suite_summary.json')
    return results
