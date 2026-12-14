"""Independent trace-accounting checks and complete case tables, including failures."""
import collections
import csv
import json
from pathlib import Path
import statistics as st
import zipfile
from v76_io import read,write
from v80_common import csvout

def truth(x):return x in (True,'True','true','1',1)

def audit(root):
    root=Path(root);errors=[];flat=[];checked=0
    for role in ('dev_fit','dev_check','confirm'):
        for path in sorted((root/role/'traces').glob('*/summary.json')):
            s=read(path)
            if s['status']!='completed':
                flat.append(dict(trace_id=s['trace_id'],role=role,accuracy=s['thresholds'][1],policy=s['exploration']['name'],
                    scenario=s['scenario'],method=s['method'],replicate=s['replicate'],status=s['status'],rounds=0))
                continue
            with path.with_name('rounds.csv').open(encoding='utf-8-sig',newline='') as f:rr=list(csv.DictReader(f))
            def error(message):errors.append(dict(trace_id=s['trace_id'],error=message))
            if len(rr)!=s['rounds']:error('round count')
            p,a,d=s['thresholds'];n_bad=0;probes=0;duplicates=0
            tokens=set();phase_tail_probes=0;start=0
            for n,context in s['schedule']:
                tail=rr[start+max(0,n-40):start+n]
                phase_tail_probes+=sum('safe_expander' in r['reason'] or 'safe_minimizer' in r['reason'] for r in tail)
                start+=n
            for i,r in enumerate(rr):
                checked+=1
                if int(r['round'])!=i+1:error('round order')
                bad=(float(r['psnr_db'])<p,float(r['accuracy'])<a,float(r['latency_ms'])>d)
                if tuple(truth(r[k]) for k in ('psnr_violation','accuracy_violation','latency_violation'))!=bad:error('metric violation flags')
                n_bad+=any(bad)
                if abs(float(r['query_r'])-int(r['action'].split('_')[0][1:])/96)>1e-12:error('query cost')
                if not truth(r['selected_conditional_safe']):error('chosen action outside conditional safe set')
                probe='safe_expander' in r['reason'] or 'safe_minimizer' in r['reason']
                probes+=probe;duplicates+=probe and not truth(r['new_gp_evidence'])
                if truth(r['reset_before_action']):tokens=set()
                token=r['measurement_token']
                if token in tokens and truth(r['new_gp_evidence']):error('duplicate evidence counted fresh')
                tokens.add(token)
                if truth(r['gp_resolution_claim']) and int(r['optimistic_lower_rate_candidates'])!=0:error('false GP resolution claim')
                if truth(r.get('progress_pause_active',False)) and r['exploration_state']!='EVIDENCE_PAUSE':error('progress pause label')
            if n_bad!=s['violations'] or probes!=s['exploration_attempts'] or duplicates!=s['duplicate_exploration_attempts']:error('summary totals')
            if abs(st.mean(float(r['query_r']) for r in rr)-s['mean_query_r'])>1e-12:error('summary average cost')
            g=s['recommendation']
            if role=='confirm':
                cert=g.get('certificate')
                if cert is None or not g.get('audit_accessed') or g.get('audit_queries')!=1:error('one-shot final audit missing')
                if cert and g['status'].startswith('certified') and not cert['passed']:error('failed certificate published')
                if g.get('alternative_candidate_after_audit'):error('post-audit candidate selection')
            flat.append(dict(trace_id=s['trace_id'],role=role,accuracy=a,policy=s['exploration']['name'],scenario=s['scenario'],method=s['method'],
                replicate=s['replicate'],status=s['status'],rounds=len(rr),violations=n_bad,mean_query_r=s['mean_query_r'],
                probes=probes,duplicate_probes=duplicates,phase_tail_probes=phase_tail_probes,
                unique_observations=s['unique_observations'],paused_rounds=s['paused_rounds'],gp_resolved_rounds=s['gp_resolved_rounds'],
                final_c=96*s['final_r'],proposal_c=96*s['proposal']['r'],terminal_stable=s['terminal_stable'],
                recommendation_status=s['recommendation_status'],alarms=s['alarms'],resets=s['resets']))
    groups=collections.defaultdict(list)
    for r in flat:groups[(r['role'],r['accuracy'],r['policy'],r['scenario'],r['method'])].append(r)
    grouped=[]
    for (role,a,policy,scenario,method),all_rows in sorted(groups.items()):
        rr=[r for r in all_rows if r['status']=='completed']
        grouped.append(dict(role=role,accuracy=a,policy=policy,scenario=scenario,method=method,cases=len(all_rows),completed=len(rr),
            rounds=sum(r['rounds'] for r in rr),violations=sum(r['violations'] for r in rr),
            mean_query_r=st.mean(r['mean_query_r'] for r in rr) if rr else None,
            probes=sum(r['probes'] for r in rr),duplicate_probes=sum(r['duplicate_probes'] for r in rr),
            phase_tail_probes=sum(r['phase_tail_probes'] for r in rr),paused_rounds=sum(r['paused_rounds'] for r in rr),
            final_c=[r['final_c'] for r in sorted(rr,key=lambda v:v['replicate'])],
            proposal_c=[r['proposal_c'] for r in sorted(rr,key=lambda v:v['replicate'])],
            statuses=dict(collections.Counter(r['recommendation_status'] for r in rr))))
    bases={(r['role'],r['accuracy'],r['scenario'],r['method'],r['replicate']):r for r in flat if r['policy']=='A_periodic'}
    paired=[]
    for r in flat:
        b=bases[(r['role'],r['accuracy'],r['scenario'],r['method'],r['replicate'])]
        if r['policy']=='A_periodic' or r['status']!='completed' or b['status']!='completed':continue
        paired.append(dict(role=r['role'],accuracy=r['accuracy'],scenario=r['scenario'],method=r['method'],replicate=r['replicate'],policy=r['policy'],
            mean_r_delta=r['mean_query_r']-b['mean_query_r'],probe_delta=r['probes']-b['probes'],duplicate_delta=r['duplicate_probes']-b['duplicate_probes'],
            tail_probe_delta=r['phase_tail_probes']-b['phase_tail_probes'],violation_delta=r['violations']-b['violations'],
            final_c_delta=r['final_c']-b['final_c'],proposal_c_delta=r['proposal_c']-b['proposal_c'],
            baseline_status=b['recommendation_status'],recommendation_status=r['recommendation_status']))
    csvout(flat,root/'case_results.csv');csvout(grouped,root/'case_groups.csv');csvout(paired,root/'paired_cases.csv')
    write(grouped,root/'case_groups.json')
    out=dict(errors=errors,checked_rounds=checked,trace_count=len(flat),completed=sum(r['status']=='completed' for r in flat),
        guard_infeasible=sum(r['status']=='guard_infeasible' for r in flat),
        source_kind=read(root/'settings.json')['source_kind'],neural_training=False,scope='accounting and safety-flag checks; not proof of GP calibration')
    write(out,root/'audit_v83.json')
    if errors:raise RuntimeError('V83 accounting audit failed: '+str(errors[:3]))
    print('V83_AUDIT',dict(checked_rounds=checked,errors=len(errors)),flush=True)
    return out

def render(root):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);figs=root/'figures';figs.mkdir(exist_ok=True)
    settings=read(root/'settings.json');g=read(root/'case_groups.json')
    gg=[r for r in g if r['role']=='confirm']
    if not gg:return
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'svg.fonttype':'path'})
    synthetic=settings['synthetic']
    label=('SYNTHETIC ENGINEERING FIXTURE: '+settings['args']['fixture_case']) if synthetic else 'FIXED NEURAL MEASUREMENT BANK REPLAY; no retraining'
    def finish(fig,name):
        fig.text(.5,.012,label+' | failures retained; DEV-only selection',ha='center',fontsize=8,color='#a13333' if synthetic else '#333333')
        for ext in ('png','svg'):fig.savefig(figs/(name+'.'+ext),dpi=170,bbox_inches='tight')
        plt.close(fig)
    for a in sorted(set(r['accuracy'] for r in gg)):
        fig,axes=plt.subplots(2,3,figsize=(13,7.4))
        for row,scenario in enumerate(('stationary_rayleigh','awgn_to_rayleigh')):
            rr=sorted((r for r in gg if r['accuracy']==a and r['scenario']==scenario and r['method']=='declared_reset'),key=lambda r:r['policy'])
            if not rr:continue
            x=np.arange(len(rr));names=[r['policy'].split('_')[0] for r in rr]
            for col,key in enumerate(('mean_query_r','probes','violations')):
                vals=[r[key] if r[key] is not None else np.nan for r in rr]
                axes[row,col].bar(x,vals,color=['#2873a6' if n=='A' else '#829cac' if n=='B' else '#db741c' for n in names])
                axes[row,col].set_xticks(x,names);axes[row,col].set_title(scenario+' / '+key)
                axes[row,col].set_xlabel('Prespecified policy case')
        fig.suptitle(f'Acc target {a*100:g}%: cost, exploration and violations',fontsize=14)
        fig.subplots_adjust(top=.89,bottom=.13,hspace=.45,wspace=.3)
        finish(fig,f'01_case_cost_A{a*100:g}')
        # Use the predeclared G combination for visualization, never a test-selected winner.
        for scenario in ('stationary_rayleigh','awgn_to_rayleigh','late_shift_after_pause'):
            chosen=[]
            for path in (root/'confirm/traces').glob('*/summary.json'):
                s=read(path)
                if (s['status']=='completed' and s['thresholds'][1]==a and s['scenario']==scenario
                    and s['method']=='detected_reset' and s['replicate']==0
                    and s['exploration']['name'] in ('A_periodic','B_v82_matched','G_combined16')):chosen.append((s,path))
            if not chosen:continue
            fig,axes=plt.subplots(4,1,figsize=(11.7,9.3),sharex=True)
            colors={'A_periodic':'#2873a6','B_v82_matched':'#829cac','G_combined16':'#db741c'}
            for s,path in sorted(chosen,key=lambda x:x[0]['exploration']['name']):
                with path.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
                x=[int(r['round']) for r in rr];name=s['exploration']['name'];color=colors[name]
                for ax,key in zip(axes,('query_r','incumbent_r','psnr_db','accuracy')):
                    ax.plot(x,[float(r[key]) for r in rr],label=name,color=color,lw=1.1)
            for ax,key in zip(axes,('Actual query R','Incumbent R','Actual query PSNR (dB)','Actual query accuracy')):ax.set_ylabel(key)
            axes[0].legend(ncol=3,fontsize=8);axes[2].axhline(settings['args']['psnr'],color='#ad3333',ls='--');axes[3].axhline(a,color='#ad3333',ls='--')
            axes[3].set_xlabel('Controller round');fig.suptitle(f'{scenario} / Acc {a*100:g}% / detected reset / replicate 0',fontsize=13)
            fig.subplots_adjust(top=.92,bottom=.09,hspace=.2)
            finish(fig,f'02_trace_{scenario}_A{a*100:g}')

def diagnostics(root):
    root=Path(root);target=root/'v83_diagnostics.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==target or p.name in ('.run.lock','partial.json') or p.suffix in ('.npz','.pt','.pth','.pyc'):continue
            z.write(p,p.relative_to(root))
    print('V83_DIAGNOSTICS',target,flush=True)
