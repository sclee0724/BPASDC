"""Compare all requested QoS targets and all recovery methods, retaining failures."""
import collections
import csv
import json
from pathlib import Path
import statistics as st
import zipfile
from v76_io import read,write
from v80_common import csvout


def truth(x):return x in (True,'True','true','1',1)
def parsed(x):return json.loads(x) if isinstance(x,str) and x else x


def development_summary(results,root):
    grouped=collections.defaultdict(list)
    for r in results:grouped[(r['role'],r['thresholds'][1],r['exploration']['name'],r['method'])].append(r)
    output=[]
    for (role,a,policy,method),all_rows in sorted(grouped.items()):
        rr=[r for r in all_rows if r['status']=='completed']
        output.append(dict(role=role,accuracy=a,policy=policy,method=method,scheduled=len(all_rows),completed=len(rr),
            mean_query_r=st.mean(r['mean_query_r'] for r in rr) if rr else None,
            violations=sum(r['violations'] for r in rr),stable=sum(r['terminal_stable'] for r in rr),
            smaller_r_proposals=sum(r['proposal']['r'] is not None and r['proposal']['r']<.5 for r in rr),
            validation_queries=sum(r['revalidation_queries'] for r in rr),validation_violations=sum(r['revalidation_violations'] for r in rr),
            releases=sum(len(r['release_events']) for r in rr)))
    csvout(output,Path(root)/'development_feasibility.csv')
    write(dict(rows=output,targets_prespecified=True,accuracy_target_selected=False,confirmation_used=False,
        scope='DEV feasibility/cost report, not proof of performance or an automatic QoS relaxation'),Path(root)/'development_feasibility.json')


def audit(root):
    root=Path(root);errors=[];results=[];events=[];phases=[];round_count=0
    for path in sorted(root.glob('*/traces/*/summary.json')):
        s=read(path);rr=[]
        if path.with_name('rounds.csv').exists():
            with path.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        def err(message):errors.append(dict(trace_id=s['trace_id'],error=message))
        if len(rr)!=s['rounds']:err('round count')
        p,a,d=s['thresholds'];bad_count=0;validation_count=0;validation_bad=0;tokens=set();blocked=set()
        release={r['round']:r for r in s.get('release_events',[])}
        bans=collections.defaultdict(list)
        for r in s.get('quarantine_events',[]):bans[r['round']].append(r)
        starts=[e for e in s.get('recovery_events',[]) if e['kind']=='validation_start']
        ids=[(e['action'],e['generation']) for e in starts]
        if len(ids)!=len(set(ids)):err('repeated validation window in same action/generation')
        for i,r in enumerate(rr):
            round_count+=1;bad=(float(r['psnr_db'])<p,float(r['accuracy'])<a,float(r['latency_ms'])>d)
            if int(r['round'])!=i+1:err('round order')
            if bad!=tuple(truth(r[k]) for k in ('psnr_violation','accuracy_violation','latency_violation')):err('violation flags')
            if truth(r['raw_violation'])!=any(bad):err('raw violation')
            bad_count+=any(bad)
            if abs(float(r['query_r'])-int(r['action'].split('_')[0][1:])/96)>1e-12:err('query cost')
            if not truth(r['selected_conditional_safe']):err('query outside original GP/guard safety eligibility')
            if truth(r['reset_before_action']):
                tokens=set()
                if i==0 or not truth(rr[i-1]['reset_next_round']):err('noncausal reset')
            if s['method'] in ('no_reset','no_reset_revalidate') and truth(r['reset_before_action']):err('no-reset GP reset')
            token=r['measurement_token']
            if token in tokens and truth(r['new_gp_evidence']):err('cached observation counted fresh')
            tokens.add(token)
            validation=truth(r['is_revalidation']);validation_count+=validation;validation_bad+=validation and any(bad)
            if s['method']=='no_reset_revalidate':
                declared=set(parsed(r['quarantined_keys_before']))
                if declared!=blocked:err('quarantine before-state mismatch')
                if r['action'] in blocked and not validation:err('quarantined action used for normal operation')
                if validation:
                    if r['action'] not in blocked or r['reason']!='quarantine_revalidation':err('unlabelled validation')
                    if int(r['revalidation_attempt'])>s['recovery']['max_validation_queries']:err('validation query cap')
                elif not truth(r['selected_operational_eligible']):err('normal query outside operational eligibility')
                for ban in bans[i+1]:blocked.add(ban['action'])
                if i+1 in release:
                    rel=release[i+1];cert=rel['certificate']
                    if not validation or not cert['passed'] or rel['distinct_tokens']<s['recovery']['min_validation_tokens']:err('release without validation certificate')
                    if cert['n']!=len(read(root/'data_roles.json')['roles'][s['role']]):err('image count inflated by repeated panels')
                    if cert['lower'][0]<p or cert['lower'][1]<a or cert['latency_upper']>d:err('invalid release thresholds')
                    blocked.discard(rel['action'])
                if set(parsed(r['quarantined_keys_after']))!=blocked:err('quarantine after-state mismatch')
            if truth(r.get('gp_resolution_claim',False)) and int(r['optimistic_lower_rate_candidates'])!=0:err('false GP resolution claim')
        if rr:
            if abs(st.mean(float(r['query_r']) for r in rr)-s['mean_query_r'])>1e-12:err('query mean excludes some transmissions')
            if bad_count!=s['violations'] or validation_count!=s['revalidation_queries'] or validation_bad!=s['revalidation_violations']:err('summary accounting')
        if s.get('proposal',{}).get('action') in blocked:err('quarantined final proposal')
        gate=s.get('recommendation',{})
        expects=s['role']=='confirm' and s['status']=='completed' and s.get('proposal',{}).get('action') is not None
        if expects and (not gate.get('audit_accessed') or gate.get('audit_queries')!=1):err('single final audit missing')
        if gate.get('status','').startswith('certified') and not gate['certificate']['passed']:err('failed audit recommendation')
        if gate.get('alternative_candidate_after_audit'):err('post-audit candidate switching')
        phases.extend(dict(trace_id=s['trace_id'],role=s['role'],accuracy=a,policy=s['exploration']['name'],method=s['method'],scenario=s['scenario'],replicate=s['replicate'],**ph) for ph in s.get('phases',[]))
        events.extend(dict(trace_id=s['trace_id'],role=s['role'],accuracy=a,policy=s['exploration']['name'],method=s['method'],scenario=s['scenario'],replicate=s['replicate'],**ev) for ev in s.get('recovery_events',[]))
        results.append(dict(trace_id=s['trace_id'],role=s['role'],accuracy=a,policy=s['exploration']['name'],method=s['method'],scenario=s['scenario'],replicate=s['replicate'],
            status=s['status'],rounds=len(rr),scheduled_rounds=s.get('scheduled_rounds',s['rounds']),mean_query_r=s.get('mean_query_r'),
            violations=s.get('violations'),revalidation_queries=s.get('revalidation_queries',0),revalidation_violations=s.get('revalidation_violations',0),
            quarantines=len(s.get('quarantine_events',[])),releases=len(s.get('release_events',[])),
            watchdog_queries=s.get('watchdog_rounds',0),bo_probes=s.get('exploration_attempts',0),
            recovery_fallback_queries=s.get('quarantine_fallback_queries',0),terminal_stable=s['terminal_stable'],
            final_c=96*s['final_r'] if s.get('final_r') is not None else None,
            proposal_c=96*s['proposal']['r'] if s.get('proposal',{}).get('r') is not None else None,
            final_audit_passed=gate.get('status','').startswith('certified'),resets=s.get('resets',[]),alarms=s.get('alarms',[])))
    grouped=collections.defaultdict(list)
    for r in results:grouped[tuple(r[k] for k in ('role','accuracy','policy','scenario','method'))].append(r)
    groups=[]
    for (role,a,policy,sc,method),rr in sorted(grouped.items()):
        done=[r for r in rr if r['status']=='completed'];actual=[r for r in rr if r['rounds']]
        groups.append(dict(role=role,accuracy=a,policy=policy,scenario=sc,method=method,traces=len(rr),completed=len(done),
            actual_rounds=sum(r['rounds'] for r in actual),mean_query_r=st.mean(r['mean_query_r'] for r in actual) if actual else None,
            time_weighted_query_r=sum(r['mean_query_r']*r['rounds'] for r in actual)/sum(r['rounds'] for r in actual) if actual else None,
            violations=sum(r['violations'] for r in actual),revalidation_queries=sum(r['revalidation_queries'] for r in actual),
            revalidation_violations=sum(r['revalidation_violations'] for r in actual),quarantines=sum(r['quarantines'] for r in actual),releases=sum(r['releases'] for r in actual),
            final_audit_passes=sum(r['final_audit_passed'] for r in rr),terminal_stable=sum(r['terminal_stable'] for r in rr),
            final_c=[r['final_c'] for r in sorted(rr,key=lambda v:v['replicate'])],proposal_c=[r['proposal_c'] for r in sorted(rr,key=lambda v:v['replicate'])]))
    csvout(results,root/'trace_metrics.csv');csvout(groups,root/'comparison_groups.csv');write(groups,root/'comparison_groups.json')
    csvout(events,root/'recovery_events.csv');csvout(phases,root/'phase_metrics.csv')
    write(dict(errors=errors,checked_rounds=round_count,traces=len(results),completed=sum(r['status']=='completed' for r in results),
        scope='Accounting, quarantine/release eligibility, distinct-panel evidence, causal reset; not a formal GP safety guarantee'),root/'audit_v85.json')
    if errors:raise RuntimeError('V85 audit failed: '+str(errors[:3]))
    print('V85_AUDIT',len(results),'traces',round_count,'rounds, errors=0',flush=True)


def render(root):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    settings=read(root/'settings.json');groups=read(root/'comparison_groups.json');records=[]
    for p in sorted(root.glob('confirm/traces/*/summary.json')):
        s=read(p)
        if s['status']!='completed':continue
        with p.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        records.append((s,rr))
    if not records:return
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'svg.fonttype':'path'})
    colors={'no_reset':'#2873a6','no_reset_revalidate':'#238266','declared_reset':'#9a92a3','detected_reset':'#dc761e'}
    methods=settings['args']['methods'].split(',');targets=sorted({s['thresholds'][1] for s,_ in records})
    label='SYNTHETIC ENGINEERING ONLY' if settings['synthetic'] else 'FROZEN NEURAL MEASUREMENT BANK REPLAY; no retraining'
    def finish(fig,name):
        fig.text(.5,.012,label+' | validation cost/violations included | timelines: completed traces; tables retain abstentions',ha='center',fontsize=8)
        for ext in ('png','svg'):fig.savefig(out/(name+'.'+ext),dpi=160,bbox_inches='tight')
        plt.close(fig)
    # Accuracy is a QoS requirement, not a test-selected hyperparameter winner.
    fig,axes=plt.subplots(len(targets),3,figsize=(13,3*len(targets)),squeeze=False)
    for row,a in enumerate(targets):
        for col,key in enumerate(('time_weighted_query_r','violations','revalidation_queries')):
            vals=[]
            for method in methods:
                rr=[g for g in groups if g['role']=='confirm' and g['accuracy']==a and g['method']==method and g['actual_rounds']]
                if key=='time_weighted_query_r':val=sum(g[key]*g['actual_rounds'] for g in rr)/sum(g['actual_rounds'] for g in rr) if rr else np.nan
                else:val=sum(g[key] for g in rr)
                vals.append(val)
            names={'no_reset':'base','no_reset_revalidate':'quarantine','declared_reset':'declared','detected_reset':'detected'}
            axes[row,col].bar(range(len(methods)),vals,color=[colors[m] for m in methods]);axes[row,col].set_xticks(range(len(methods)),[names[m] for m in methods],rotation=12)
            axes[row,col].set_title(f'Accuracy {a*100:g}% / {key}',fontsize=10)
    fig.suptitle('Accuracy target comparison: same frozen model and paired seeds',fontsize=15)
    fig.subplots_adjust(top=.93,bottom=.10,hspace=.4,wspace=.3);finish(fig,'01_accuracy_cost_and_safety')
    for a in targets:
        for policy in sorted({s['exploration']['name'] for s,_ in records}):
            for sc in sorted({s['scenario'] for s,_ in records}):
                selected=[(s,rr) for s,rr in records if s['thresholds'][1]==a and s['exploration']['name']==policy and s['scenario']==sc and s['replicate']==0]
                if not selected:continue
                fig,axes=plt.subplots(5,1,figsize=(12,11),sharex=True)
                for s,rr in selected:
                    x=[int(r['round']) for r in rr];color=colors[s['method']]
                    for ax,key in zip(axes,('query_r','incumbent_r','psnr_db','accuracy')):
                        ax.plot(x,[float(r[key]) if r[key] else np.nan for r in rr],color=color,label=s['method'],lw=1.1)
                    if s['method']=='no_reset_revalidate':
                        axes[4].step(x,[int(r['quarantine_count_after']) for r in rr],where='post',color=color,label='quarantined actions')
                        val=[r for r in rr if truth(r['is_revalidation'])]
                        axes[0].scatter([int(r['round']) for r in val],[float(r['query_r']) for r in val],marker='x',s=22,color='#b13b3b',label='charged revalidation query',zorder=5)
                        for ev in s['release_events']:axes[4].axvline(ev['round'],color='#a45b1b',ls=':',lw=.8)
                for ax,lab in zip(axes,('Actual transmitted R','Operational incumbent R','Actual query PSNR (dB)','Actual query accuracy','Quarantine count / releases')):
                    ax.set_ylabel(lab);clock=0
                    for n,ctx in selected[0][0]['schedule']:
                        if clock:ax.axvline(clock+.5,color='#777777',ls=':',lw=.8)
                        clock+=n
                reference=selected[0][1]
                axes[1].plot([int(r['round']) for r in reference],[float(r['reference_r']) if r['reference_r'] else np.nan for r in reference],color='black',ls='--',lw=1,label='posthoc grid R*')
                axes[2].axhline(settings['args']['psnr'],color='#b13b3b',ls='--');axes[3].axhline(a,color='#b13b3b',ls='--')
                axes[0].legend(ncol=2,fontsize=8);axes[1].legend(fontsize=8);axes[4].legend(fontsize=8,loc='upper right')
                axes[-1].set_xlabel('Controller round; replicate 0, same run for every panel')
                fig.suptitle(f'{policy} / {sc} / Acc {a*100:g}% / same nominal SNR',fontsize=14)
                fig.subplots_adjust(top=.94,bottom=.08,hspace=.2);finish(fig,f'02_{policy[0]}_{sc}_A{a*100:g}')
    curve=root/'transceiver_fixed_bank_curves.csv'
    if curve.exists():
        with curve.open(encoding='utf-8-sig') as f:cc=list(csv.DictReader(f))
        fig,axes=plt.subplots(2,2,figsize=(12,7))
        for col,ctx in enumerate(sorted({c['context'] for c in cc})):
            for mode in ('quality','balanced','slim'):
                sub=sorted((r for r in cc if r['context']==ctx and r['mode']==mode),key=lambda r:int(r['c']))
                for row,key in enumerate(('psnr_db','accuracy')):axes[row,col].plot([float(r['r']) for r in sub],[float(r[key]) for r in sub],label=mode)
            axes[0,col].set_title(ctx+' / PSNR');axes[0,col].axhline(settings['args']['psnr'],color='#b13b3b',ls='--')
            for a in targets:axes[1,col].axhline(a,ls='--',lw=.8,label=f'target {a*100:g}%')
            for ax in axes[:,col]:ax.set_xlabel('R=c/96');ax.legend(fontsize=8)
        fig.suptitle('Unchanged slimmable transceiver, posthoc validation-bank curves')
        fig.subplots_adjust(top=.9,bottom=.1,hspace=.3);finish(fig,'03_frozen_transceiver')


def diagnostics(root):
    root=Path(root);target=root/'v85_diagnostics.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==target or p.name in ('.run.lock','partial.json') or p.suffix in ('.pt','.pth','.npz','.pyc','.zip'):continue
            z.write(p,p.relative_to(root))
    print('V85_DIAGNOSTICS',target,flush=True)
