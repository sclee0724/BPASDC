"""Exploration costs, stopping states and failures are reported separately."""
import collections as co
from pathlib import Path
import statistics as st
import zipfile
import numpy as np
from v76_io import read,write
from v80_common import csvout
from v81_plot import rows


def diagnostics(root):
    root=Path(root);target=root/'v82_diagnostics.zip';tmp=root/'v82_diagnostics.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in ('.json','.csv','.png','.svg','.md','.txt'):continue
            if p.name=='partial.json' and (p.parent/'summary.json').exists():continue
            z.write(p,p.relative_to(root).as_posix())
        for p in sorted(Path(__file__).parent.glob('*.py')):z.write(p,'code/'+p.name)
    tmp.replace(target);print('V82_DIAGNOSTICS',str(target),flush=True);return target


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    settings=read(root/'settings.json');synthetic=settings['args']['synthetic']
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                        'axes.grid':True,'grid.alpha':.17,'svg.fonttype':'path'})
    def finish(fig,name):
        if synthetic:fig.text(.99,.002,'SYNTHETIC STRESS FIXTURE - NOT NEURAL RESULTS',ha='right',fontsize=8,color='#AD3333')
        for ext in ('png','svg'):fig.savefig(out/(name+'.'+ext),dpi=165,bbox_inches='tight',pad_inches=.14)
        plt.close(fig)
    lockpath=root/'exploration_selection_lock.json'
    if not lockpath.exists():return
    lock=read(lockpath);csvout(lock['validation'],root/'exploration_validation.csv')
    qs=[r['thresholds'] for r in lock['selected']]
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.1))
    colors=['#2873A6','#DB741C','#248466','#855BA6','#7E858B']
    for i,q in enumerate(qs):
        rr=[r for r in lock['validation'] if r['thresholds']==q]
        for r in rr:
            marker='o' if r['qualified'] else 'x'
            axes[0].scatter(r['mean_query_r'],100*r['later_violation_rate'],color=colors[i%5],marker=marker,s=55)
            axes[1].scatter(r['exploration_attempts'],r['own_development_lower_r_certificates'],color=colors[i%5],marker=marker,s=55)
        axes[0].plot([],[],color=colors[i%5],label=f'Acc {q[1]*100:g}%')
    axes[0].set_xlabel('DEV mean actual query R');axes[0].set_ylabel('DEV later QoS violations (%)');axes[0].legend()
    axes[1].set_xlabel('DEV exploratory queries');axes[1].set_ylabel('Own-DEV lower-R certificate count')
    fig.suptitle('Exploration control: development trade-off (x = unqualified)',fontsize=12)
    fig.text(.5,.015,'GP uncertainty and QoS targets are unchanged. A low query cost cannot compensate for quality/safety regression.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.92]);finish(fig,'01_exploration_development')
    ss=[read(p) for p in sorted((root/'confirm/traces').glob('*/summary.json'))]
    if not ss:return
    groups=co.defaultdict(list)
    for s in ss:groups[(tuple(s['thresholds']),s['exploration']['name'],s['scenario'],s['method'],s['watchdog'],s['pilot_n'])].append(s)
    aggregate=[];phases=[];pause=[]
    cache={}
    def records(s):
        ident=s['trace_id']
        if ident not in cache:cache[ident]=rows(root/'confirm/traces'/ident/'rounds.csv')
        return cache[ident]
    for (q,policy,sc,method,w,pilot),rr in sorted(groups.items()):
        done=[r for r in rr if r['status']=='completed'];n=sum(r['rounds'] for r in done)
        aggregate.append(dict(psnr=q[0],accuracy=q[1],policy=policy,scenario=sc,method=method,watchdog=w,pilot_n=pilot,
            scheduled=len(rr),completed=len(done),rounds=n,statuses=dict(co.Counter(r['recommendation_status'] for r in rr)),
            raw_violations=sum(r['violations'] for r in done),
            mean_query_r=st.mean(r['mean_query_r'] for r in done) if done else None,
            exploratory_queries=sum(r['exploration_attempts'] for r in done),
            duplicate_exploratory_queries=sum(r['duplicate_exploration_attempts'] for r in done),
            paused_rounds=sum(r['paused_rounds'] for r in done),gp_resolved_rounds=sum(r['gp_resolved_rounds'] for r in done),
            guard_hold_rounds=sum(r['guard_hold_rounds'] for r in done),
            terminal_stable=sum(r['terminal_stable'] for r in done),
            final_lower_r_passes=sum(r['recommendation_status']=='certified_lower_r' for r in done)))
        for s in done:
            phases.extend(dict(trace_id=s['trace_id'],accuracy=q[1],policy=policy,method=method,scenario=sc,replicate=s['replicate'],**p) for p in s['phases'])
            pause.extend(dict(trace_id=s['trace_id'],policy=policy,accuracy=q[1],scenario=sc,method=method,**event) for event in s['exploration_transitions'])
    csvout(aggregate,root/'comparison_table.csv');csvout(phases,root/'phase_table.csv');csvout(pause,root/'exploration_transitions.csv')
    pilot=16 if any(s['pilot_n']==16 for s in ss) else ss[0]['pilot_n']
    watchdog=2 if any(s['watchdog']==2 for s in ss) else ss[0]['watchdog']
    methods=[('no_reset','No reset','#2873A6'),('declared_reset','Declared reset','#DB741C'),('detected_reset','Detected reset','#248466')]
    def pick(q,policy,sc,method):
        return sorted([s for s in ss if s['thresholds']==q and s['exploration']['name']==policy and s['scenario']==sc and s['method']==method
            and s['watchdog']==watchdog and s['pilot_n']==pilot and s['status']=='completed'],key=lambda s:s['replicate'])
    def envelope(ax,rr,key,color,label,scale=1):
        v=np.array([[float(r[key])*scale for r in records(s)] for s in rr]);x=np.arange(1,v.shape[1]+1)
        ax.fill_between(x,v.min(0),v.max(0),color=color,alpha=.12,linewidth=0)
        ax.plot(x,np.median(v,axis=0),color=color,lw=1.5,label=label)
    states={'SEARCH':0,'PERIODIC':0,'GP_RESOLVED':1,'EVIDENCE_PAUSE':2,'SAFETY_HOLD':3,'DETECTOR_UNQUALIFIED_GUARD_ONLY':4}
    for selected in lock['selected']:
        q=selected['thresholds'];adaptive=selected['exploration']['name'];tag=f'P{q[0]:g}_A{q[1]*100:g}'
        fig,axes=plt.subplots(4,2,figsize=(12,10),sharex='col')
        for col,sc in enumerate(('stationary_awgn','stationary_rayleigh')):
            for policy,color,label in [('periodic_v81',colors[0],'Periodic'),(adaptive,colors[1],'Adaptive')]:
                rr=pick(q,policy,sc,'no_reset')
                if not rr:continue
                data=records(rr[0]);x=np.arange(1,len(data)+1)
                axes[0,col].plot(x,[float(r['query_r']) for r in data],color=color,lw=.9,label=label+' actual query (run0)')
                envelope(axes[1,col],rr,'incumbent_r',color,label+' incumbent')
                axes[2,col].plot(x,[float(r['psnr_db']) for r in data],color=color,lw=1,label=label+' actual PSNR (run0)')
                axes[3,col].step(x,[states.get(r['exploration_state'],0) for r in data],where='post',color=color,label=label)
            axes[0,col].set_title(sc);axes[0,col].legend(fontsize=7)
            axes[2,col].axhline(q[0],color='#AD3333',ls='--',lw=1)
            axes[3,col].set_yticks([0,1,2,3,4],['search','GP-resolved','evidence pause','guard hold','detector guard']);axes[3,col].set_xlabel('Controller round')
        for ax,label in zip(axes[:,0],('Actual query R','Incumbent R','PSNR (dB)','Exploration state')):ax.set_ylabel(label)
        fig.suptitle(f'Stationary convergence vs continued probing | {tag}',fontsize=13)
        fig.text(.5,.012,'Actual queries/PSNR/state use fixed replicate0; incumbent is median/min-max. Evidence pause is not a global-optimality claim.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.04,1,.95]);finish(fig,'02_stationary_'+tag)
        # Shift comparisons retain the same GP, target, detector and guard timer.
        for sc in ('awgn_to_rayleigh','channel_roundtrip','late_shift_after_pause'):
            if not any(s['scenario']==sc for s in ss):continue
            fig,axes=plt.subplots(3,2,figsize=(12,8),sharex='col')
            any_rows=False
            for col,policy in enumerate(('periodic_v81',adaptive)):
                first=None
                for method,label,color in methods:
                    rr=pick(q,policy,sc,method)
                    if not rr:continue
                    any_rows=True;first=rr[0]
                    for ax,key,scale in zip(axes[:,col],('incumbent_r','psnr_db','accuracy'),(1,1,100)):envelope(ax,rr,key,color,label,scale)
                if first:
                    clock=0
                    for n,context in first['schedule']:
                        if clock:
                            for ax in axes[:,col]:ax.axvline(clock+.5,color='#8997A1',ls=':',lw=1)
                        if context.startswith('rayleigh'):
                            for ax in axes[:,col]:ax.axvspan(clock+.5,clock+n+.5,color='#8997A1',alpha=.10)
                        clock+=n
                axes[0,col].set_title(policy);axes[1,col].axhline(q[0],color='#AD3333',ls='--',lw=1)
                axes[2,col].axhline(100*q[1],color='#AD3333',ls='--',lw=1);axes[2,col].set_xlabel('Controller round')
                axes[0,col].legend(fontsize=7,ncol=3)
            if not any_rows:plt.close(fig);continue
            for ax,label in zip(axes[:,0],('Incumbent R','Actual PSNR (dB)','Actual accuracy (%)')):ax.set_ylabel(label)
            fig.suptitle(f'{sc} | {tag} | fixed nominal SNR | median/min-max',fontsize=12)
            fig.text(.5,.012,'Changes are observed after exposure. CQI monitoring continues in paused states; declared/detected reset clears the pause and old online evidence.',ha='center',fontsize=8)
            fig.tight_layout(rect=[0,.04,1,.94]);finish(fig,'03_'+sc+'_'+tag)
        # All five policies, including strict-only and guard-latch ablations.
        data=[r for r in aggregate if r['accuracy']==q[1] and r['psnr']==q[0] and r['scenario']=='stationary_rayleigh'
              and r['method']=='no_reset' and r['watchdog']==watchdog and r['pilot_n']==pilot]
        data.sort(key=lambda r:r['policy']);fig,axes=plt.subplots(1,3,figsize=(13,5.8))
        labels=[r['policy'].replace('_','\n',1) for r in data];x=np.arange(len(data))
        for ax,key,title in zip(axes,('mean_query_r','exploratory_queries','final_lower_r_passes'),('Actual query cost','Exploratory queries','Final lower-R audit passes')):
            values=[r[key] if r[key] is not None else np.nan for r in data]
            bars=ax.bar(x,values,color=colors[:len(data)]);ax.bar_label(bars,fmt='%.3g',padding=3,fontsize=8)
            ax.set_xticks(x,labels,rotation=35,ha='right',fontsize=6.8);ax.set_title(title,fontsize=10)
        fig.suptitle('Exploration control ablations | '+tag+' | stationary Rayleigh',fontsize=12)
        fig.text(.5,.012,'Guard-only and abstention do not count as optimized lower-R passes. Development recommendation remains locked regardless of these outcomes.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.05,1,.92]);finish(fig,'04_ablations_'+tag)
    write(dict(synthetic=synthetic,source_kind=settings['source_kind'],
        claims=dict(gp_resolved='Conditional on empirical GP model/interval assumptions, finite grid only.',
                    evidence_pause='Budget/stale-feedback pause; lower-rate ambiguity may remain.',
                    safety_hold='Guard fallback, not optimization convergence.'),
        shown_pilot_n=pilot,shown_watchdog=watchdog,controller_reference_input=False),root/'figure_scope.json')
