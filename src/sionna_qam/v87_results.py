"""Two primary methods; retain costs, failures, abstentions and legacy diagnostics."""
import collections
import csv
from pathlib import Path
import statistics as st
import zipfile
from v76_io import read,write
from v80_common import csvout
from v85_results import truth,parsed,development_summary


def audit(root):
    root=Path(root);errors=[];metrics=[];events=[];round_count=0
    roles=read(root/'data_roles.json')['roles']
    for path in sorted(root.glob('*/traces/*/summary.json')):
        s=read(path)
        rr=[]
        if path.with_name('rounds.csv').exists():
            with path.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        def err(message):errors.append(dict(trace_id=s['trace_id'],error=message))
        fixed=s['method']!='legacy_no_reset';blocked=set();tokens=set();count=0;probe_count=0;bad_probe=0;previous_store=None
        by_round=collections.defaultdict(list)
        for e in s.get('recovery_events',[]):
            by_round[e['round']].append(e)
            events.append(dict(trace_id=s['trace_id'],role=s['role'],method=s['method'],scenario=s['scenario'],accuracy=s['thresholds'][1],**e))
        starts=[(e['epoch'],e['action']) for e in s.get('recovery_events',[]) if e['kind']=='confirmation_start']
        if len(starts)!=len(set(starts)):err('Repeated physical-confirmation window for same action/epoch')
        for i,r in enumerate(rr):
            round_count+=1;p,a,d=s['thresholds']
            bad=(float(r['psnr_db'])<p,float(r['accuracy'])<a,float(r['latency_ms'])>d)
            if int(r['round'])!=i+1:err('Round order')
            if bad!=tuple(truth(r[k]) for k in ('psnr_violation','accuracy_violation','latency_violation')):err('QoS flag mismatch')
            count+=any(bad)
            if truth(r['raw_violation'])!=any(bad):err('Raw violation mismatch')
            if abs(float(r['query_r'])-int(r['action'].split('_')[0][1:])/96)>1e-12:err('Physical query R mismatch')
            if not truth(r['selected_conditional_safe']):
                # Explicit current-measurement seed exception, never silently
                # relabelled as an original GP-bound certificate.
                cert=parsed(r.get('selected_current_certificate'))
                needed=1 if truth(r.get('is_confirmation')) else s.get('stability',{}).get('min_panels',2)
                if not truth(r.get('selected_current_empirical_certificate')) or not cert or not cert['passed'] or int(r['selected_current_empirical_panels'])<needed:
                    err('Query outside GP/guard/current-empirical eligibility')
                elif cert['n']!=len(roles[s['role']]):err('Inflated current-empirical image count')
            if truth(r['reset_before_action']):
                if s['method'] in ('no_reset','legacy_no_reset'):err('No-reset cleared the GP')
                if i==0 or not truth(rr[i-1]['reset_next_round']):err('Noncausal GP reset')
                tokens=set()
            if r['measurement_token'] in tokens and truth(r['new_gp_evidence']):err('Duplicate GP evidence')
            tokens.add(r['measurement_token'])
            if fixed:
                for e in by_round[i+1]:
                    if e['kind']=='exclude' and e.get('timing')=='decision':blocked.add(e['action'])
                if set(parsed(r['quarantined_keys_before']))!=blocked:err('Excluded before-state mismatch')
                is_probe=truth(r['is_confirmation']);probe_count+=is_probe;bad_probe+=is_probe and any(bad)
                if r['action'] in blocked and not truth(r['is_revalidation']):err('Excluded arm transmitted outside labelled revalidation')
                if truth(r['is_revalidation']) and (not is_probe or r['reason']!='revalidate_after_observed_improvement'):err('Unlabelled retry')
                if int(r['watchdog_timer_remaining'])!=0 or r['reason']=='violation_watchdog':err('Old two-round watchdog still active')
                if int(r['probe_queries_in_epoch'])>s['stability']['max_probe_queries']:err('Physical query budget exceeded')
                if is_probe and int(r['confirmation_attempt'])>s['stability']['max_window_queries']:err('Confirmation window exceeded')
                if not is_probe and not truth(r['selected_operational_eligible']):err('Uncertified operating arm')
                if truth(r['local_anchor_available']):
                    cert=parsed(r['rollback_certificate'])
                    if not cert or not cert['passed'] or cert['n']!=len(roles[s['role']]):err('Invalid/inflated rollback certificate')
                for e in by_round[i+1]:
                    if e['kind']=='exclude':blocked.add(e['action'])
                    if e['kind']=='release':
                        if not e['certificate']['passed'] or e['distinct_tokens']<s['stability']['min_panels']:err('Release without current physical certificate')
                        blocked.discard(e['action'])
                if set(parsed(r['quarantined_keys_after']))!=blocked:err('Excluded after-state mismatch')
                if float(r['query_r'])==.5 and not r['max_R_reason']:err('Unexplained maximum-R transmission')
                if float(r['query_r'])==.5 and not truth(r['initialization_action']) and not truth(r['reset_reanchor_action']):
                    if int(r['admissible_nonmax_count'])!=0:err('Guard selected despite an admissible nonmax candidate')
                    if r['reason']!='guard_no_admissible_nonmax_candidate':err('Unexplained non-initial maximum R')
                if truth(r['forced_seed_by_no_reset_alarm']) or truth(r['alarm_forced_seed']):err('Alarm forced the no-reset seed')
                if s['method']=='no_reset':
                    current=int(r['GP_store_observations'])
                    if previous_store is not None and current!=previous_store+int(truth(r['new_gp_evidence'])):err('No-reset GP history was deleted or inflated')
                    previous_store=current
                if truth(r['gp_resolution_claim']):err('Operational pause falsely presented as global optimum')
        if len(rr)!=s['rounds']:err('Round count')
        if rr and abs(st.mean(float(r['query_r']) for r in rr)-s['mean_query_r'])>1e-12:err('Cost excludes physical queries')
        if rr and count!=s['violations']:err('Violation total')
        if fixed and rr and (probe_count!=s['confirmation_queries'] or bad_probe!=s['confirmation_violations']):err('Probe accounting')
        gate=s.get('recommendation',{})
        if gate.get('status','').startswith('certified') and not gate['certificate']['passed']:err('Audit-failed recommendation')
        if gate.get('alternative_candidate_after_audit'):err('Audit-driven reselection')
        for k in ('audit_accessed','audit_queries'):
            if s['role']=='confirm' and s['status']=='completed' and s['proposal']['action'] is not None and gate.get(k)!=1:err('Single final audit required')
        tail=rr[-40:]
        metrics.append(dict(trace_id=s['trace_id'],role=s['role'],scenario=s['scenario'],method=s['method'],accuracy=s['thresholds'][1],replicate=s['replicate'],
            status=s['status'],rounds=len(rr),mean_R=s.get('mean_query_r'),violations=count,
            confirmation_queries=probe_count,confirmation_violations=bad_probe,
            maximum_R_queries=sum(float(r['query_r'])==.5 for r in rr),
            fallback_maximum_R_queries=sum(r['reason']=='guard_no_admissible_nonmax_candidate' for r in rr),
            last_40_maximum_R_queries=sum(float(r['query_r'])==.5 for r in tail),
            last_40_violations=sum(truth(r['raw_violation']) for r in tail),
            timer_guard_queries=sum(r['reason']=='violation_watchdog' for r in rr),
            widened_local_queries=sum(truth(r.get('local_radius_widened',False)) for r in rr),
            GP_resets=len(s.get('resets',[])),CQI_alarms=s.get('alarm_count',0),
            final_R=s.get('final_r'),proposal_R=s.get('proposal',{}).get('r'),
            final_audit_passed=gate.get('status','').startswith('certified')))
    csvout(metrics,root/'trace_metrics.csv');csvout(events,root/'stability_events.csv')
    grouped=collections.defaultdict(list)
    for r in metrics:grouped[tuple(r[k] for k in ('role','accuracy','scenario','method'))].append(r)
    aggregate=[]
    for (role,a,scenario,method),rr in sorted(grouped.items()):
        actual=[r for r in rr if r['rounds']]
        aggregate.append(dict(role=role,accuracy=a,scenario=scenario,method=method,traces=len(rr),completed=sum(r['status']=='completed' for r in rr),
            not_started=sum(r['rounds']==0 for r in rr),
            rounds=sum(r['rounds'] for r in rr),mean_R=st.mean(r['mean_R'] for r in actual) if actual else None,
            violations=sum(r['violations'] for r in rr),confirmation_queries=sum(r['confirmation_queries'] for r in rr),
            maximum_R_queries=sum(r['maximum_R_queries'] for r in rr),last_40_maximum_R_queries=sum(r['last_40_maximum_R_queries'] for r in rr),
            fallback_maximum_R_queries=sum(r['fallback_maximum_R_queries'] for r in rr),
            last_40_violations=sum(r['last_40_violations'] for r in rr),timer_guard_queries=sum(r['timer_guard_queries'] for r in rr),
            final_audit_passes=sum(r['final_audit_passed'] for r in rr)))
    csvout(aggregate,root/'comparison_groups.csv');write(aggregate,root/'comparison_groups.json')
    result=dict(errors=errors,traces=len(metrics),checked_rounds=round_count,
        completed=sum(r['status']=='completed' for r in metrics),
        scope='Physical cost, fallback eligibility, finite evidence and causal GP-reset accounting; zero errors does not mean zero QoS violations')
    write(result,root/'audit_v87.json')
    if errors:raise RuntimeError('V87 audit failed: '+str(errors[:5]))
    print('V87_AUDIT',len(metrics),'traces',round_count,'rounds; accounting errors=0',flush=True)


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    settings=read(root/'settings.json');records=[]
    for path in sorted(root.glob('confirm/traces/*/summary.json')):
        s=read(path)
        if s['replicate']!=0 or not s['rounds']:continue
        with path.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        records.append((s,rr))
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'svg.fonttype':'path'})
    labels={'no_reset':'No reset','detected_reset':'Detected reset','legacy_no_reset':'Legacy no reset (diagnostic)'}
    colors={'no_reset':'#2873a6','detected_reset':'#dc761e','legacy_no_reset':'#8c9298'}
    for a,scenario in sorted({(s['thresholds'][1],s['scenario']) for s,_ in records}):
        chosen=[(s,rr) for s,rr in records if s['thresholds'][1]==a and s['scenario']==scenario]
        primary=[(s,rr) for s,rr in chosen if s['method']!='legacy_no_reset']
        for suffix,selected in [('primary',primary),('with_legacy',chosen if len(chosen)>len(primary) else [])]:
            if not selected:continue
            fig,axes=plt.subplots(3,1,figsize=(11.5,7.3),sharex=True)
            for s,rr in sorted(selected,key=lambda v:v[0]['method']):
                for ax,k,scale in zip(axes,('query_r','psnr_db','accuracy'),(1,1,100)):
                    ax.plot([int(r['round']) for r in rr],[float(r[k])*scale for r in rr],color=colors[s['method']],label=labels[s['method']],lw=1.25)
            for ax,lab in zip(axes,('Actual transmitted R','Measured PSNR (dB)','Measured accuracy (%)')):ax.set_ylabel(lab)
            for ax,v,lab in [(axes[1],settings['args']['psnr'],f"{settings['args']['psnr']:g} dB"),(axes[2],100*a,f'{100*a:g}%')]:
                ax.axhline(v,color='#b13b3b',ls='--',lw=1);ax.text(1.01,v,lab,transform=ax.get_yaxis_transform(),va='center',color='#b13b3b',fontsize=9)
            clock=0
            for n,ctx in selected[0][0]['schedule']:
                if clock:
                    for ax in axes:ax.axvline(clock+.5,color='#69717a',ls=':',lw=.8)
                axes[0].text(clock+n/2,1.045,ctx,transform=axes[0].get_xaxis_transform(),ha='center',fontsize=9)
                clock+=n
            axes[-1].set_xlabel('Controller round');axes[-1].set_xlim(.5,clock+.5)
            handles,names=axes[0].get_legend_handles_labels()
            fig.suptitle(f'V87 | {scenario} | Accuracy target {100*a:g}%',fontsize=14,y=.985)
            fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,.94),ncol=len(selected),frameon=False)
            note='ANALYTIC ENGINEERING FIXTURE' if settings['synthetic'] else 'FROZEN NEURAL BANK REPLAY; no retraining'
            fig.text(.5,.018,note+' | all original rounds; run 0; physical confirmation costs/violations included',ha='center',fontsize=8)
            fig.subplots_adjust(top=.83,bottom=.105,left=.10,right=.88,hspace=.20)
            for ext in ('png','svg'):fig.savefig(out/f'{suffix}_{scenario}_A{100*a:g}.{ext}',dpi=160,bbox_inches='tight')
            plt.close(fig)
    # Independent constraints are compared at matched scenarios, not pooled
    # across different fractions of pre/post-change operation.
    groups=read(root/'comparison_groups.json')
    for scenario in ('stationary_awgn','stationary_rayleigh','awgn_to_rayleigh','channel_roundtrip'):
        gg=[g for g in groups if g['role']=='confirm' and g['scenario']==scenario and g['method']!='legacy_no_reset']
        if not gg:continue
        accuracies=sorted({g['accuracy'] for g in gg});methods=['no_reset','detected_reset']
        fig,axes=plt.subplots(1,3,figsize=(11.8,3.5))
        width=.34
        for j,method in enumerate(methods):
            rows={g['accuracy']:g for g in gg if g['method']==method}
            values=[[],[],[]]
            for a in accuracies:
                r=rows.get(a)
                values[0].append(r['mean_R'] if r and r['mean_R'] is not None else float('nan'))
                values[1].append(100*r['violations']/r['rounds'] if r and r['rounds'] else float('nan'))
                values[2].append(100*r['final_audit_passes']/r['traces'] if r and r['traces'] else float('nan'))
            xx=[i+(j-.5)*width for i in range(len(accuracies))]
            for ax,v in zip(axes,values):ax.bar(xx,v,width=width,color=colors[method],label=labels[method])
        for ax,label in zip(axes,('Mean actual R','Measured violation (%)','Final audit pass (%)')):
            ax.set_title(label,fontsize=10);ax.set_xticks(range(len(accuracies)),[f'{100*a:g}%' for a in accuracies]);ax.set_xlabel('Accuracy target')
        handles,names=axes[0].get_legend_handles_labels()
        fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,.9),ncol=2,frameon=False)
        fig.suptitle('Accuracy sensitivity | '+scenario,fontsize=13,y=.995)
        fig.text(.5,.015,'No-data targets keep empty R/violation bars; audit rates include not-started runs. '+
            ('ANALYTIC FIXTURE' if settings['synthetic'] else 'Frozen neural-bank replay'),ha='center',fontsize=8)
        fig.subplots_adjust(top=.70,bottom=.21,wspace=.34)
        for ext in ('png','svg'):fig.savefig(out/f'accuracy_sensitivity_{scenario}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)


def diagnostics(root):
    root=Path(root);target=root/'v87_diagnostics.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==target or p.name in ('.run.lock','partial.json') or p.suffix in ('.pt','.pth','.npz','.pyc','.zip'):continue
            z.write(p,p.relative_to(root))
    print('V87_DIAGNOSTICS',target,flush=True)
