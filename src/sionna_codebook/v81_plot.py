"""All-status accuracy-target plots; no cosmetic clipping or smoothing."""
import collections as co
import csv
from pathlib import Path
import statistics as st
import zipfile
import numpy as np
from v76_io import read, write
from v80_common import csvout


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def diagnostics(root):
    root=Path(root); target=root/'v81_diagnostics.zip'; temporary=root/'v81_diagnostics.tmp'
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in ('.json','.csv','.png','.svg','.txt','.md'): continue
            if p.name=='partial.json' and (p.parent/'summary.json').exists(): continue
            z.write(p,p.relative_to(root).as_posix())
        home=Path(__file__).parent
        for p in sorted(home.glob('*.py')): z.write(p,'code/'+p.name)
    temporary.replace(target); print('V81_DIAGNOSTICS',str(target),flush=True)
    return target


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    synthetic=read(root/'settings.json')['args'].get('synthetic',False)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.18,'svg.fonttype':'path'})
    colors=['#2873A6','#DB741C','#248466','#855BA6']
    def finish(fig,name):
        if synthetic:
            fig.text(.99,.002,'SYNTHETIC FIXTURE - NOT NEURAL RESULTS',ha='right',va='bottom',fontsize=8,color='#AD3333')
        for ext in ('png','svg'):fig.savefig(out/(name+'.'+ext),dpi=170,bbox_inches='tight',pad_inches=.15)
        plt.close(fig)
    frontier_path=root/'development/frontiers.json'
    if frontier_path.exists():
        f=read(frontier_path)['frontiers'];fig,axes=plt.subplots(1,2,figsize=(11.5,5.4))
        for col,context in enumerate(dict.fromkeys(r['context'] for r in f)):
            ax=axes[col]
            for role,style in (('dev_fit','-o'),('dev_check','--s')):
                rr=sorted((r for r in f if r['context']==context and r['role']==role),key=lambda r:r['accuracy'])
                ax.plot([100*r['accuracy'] for r in rr],[r['joint_c'] if r['joint_c'] is not None else np.nan for r in rr],style,label=role+' joint')
                base=next((r['psnr_only_c'] for r in rr if r['psnr_only_c'] is not None),None)
                if base is not None:ax.axhline(base,color='#7E858B',ls=':',lw=1)
                for r in rr:
                    if not r['feasible']:ax.annotate('infeasible',(100*r['accuracy'],47),rotation=90,fontsize=7)
            ax.set_title(context);ax.set_xlabel('Fixed accuracy target (%)');ax.set_ylabel('Minimum certified c (DEV grid)');ax.legend()
        fig.suptitle('Accuracy target changes the required rate; dotted line = PSNR-only frontier',fontsize=12)
        fig.text(.5,.015,'Development data only. Finite-grid beta3.2 certificates; the full grid is never policy input.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.06,1,.91]);finish(fig,'01_accuracy_frontiers')
    lock_path=root/'selection_lock.json'
    if not lock_path.exists(): return
    lock=read(lock_path)
    validation=lock['validation'];csvout(validation,root/'accuracy_tuning_results.csv')
    chosen=lock['choice']['selected']
    recommendation=dict(status=lock['status'],accuracy=None if not chosen else chosen['accuracy'],
        accuracy_percent=None if not chosen else 100*chosen['accuracy'],
        psnr=lock['selected'][0]['thresholds'][0],matched_profile=lock['matched_profile'],
        reason=lock['choice']['reason'],threshold_changed_online=False,
        actual_confirmation_is_separate=True)
    write(recommendation,root/'accuracy_recommendation.json')
    fig,axes=plt.subplots(1,3,figsize=(12.6,5.3))
    for i,prior in enumerate(('cold','paired')):
        rr=[r for r in validation if r['candidate']['prior']==prior]
        for ax,key in zip(axes,('mean_query_r','progress_fraction','development_proxy_pass_fraction')):
            ax.scatter([100*r['accuracy'] for r in rr],[r[key] for r in rr],s=35,color=colors[i],alpha=.75,label=prior)
            q=[r for r in rr if r['qualified']];ax.scatter([100*r['accuracy'] for r in q],[r[key] for r in q],s=80,facecolors='none',edgecolors=colors[i])
    for ax,title in zip(axes,('Actual mean query R','Lower-rate proposal fraction','Own-DEV certificate + lower R fraction')):
        ax.set_title(title,fontsize=10);ax.set_xlabel('Accuracy target (%)');ax.legend()
        if chosen:ax.axvline(100*chosen['accuracy'],color='#248466',ls='--',lw=1)
    fig.suptitle('Held-out development check: risk-qualified alone is not optimized',fontsize=12)
    fig.text(.5,.015,'Outlined points satisfy all search criteria. DEV proxy certification is not the separate final audit.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.91]);finish(fig,'02_development_qualification')
    summaries=[read(p) for p in sorted((root/'confirm/traces').glob('*/summary.json'))]
    if not summaries:return
    grouped=co.defaultdict(list)
    for s in summaries:grouped[(s['thresholds'][1],s['scenario'],s['method'],s['watchdog'],s['pilot_n'])].append(s)
    aggregate=[]
    for (a,sc,method,w,pilot),rr in sorted(grouped.items()):
        done=[r for r in rr if r['status']=='completed']
        aggregate.append(dict(accuracy_threshold=a,scenario=sc,method=method,watchdog=w,pilot_n=pilot,
            cases=len(rr),completed=len(done),statuses=dict(co.Counter(r['recommendation_status'] for r in rr)),
            violations=sum(r['violations'] for r in done),rounds=sum(r['rounds'] for r in done),
            mean_query_r=st.mean(r['mean_query_r'] for r in done) if done else None,
            terminal_stable=sum(r['terminal_stable'] for r in done)))
    csvout(aggregate,root/'comparison_table.csv')
    pilot=16 if any(s['pilot_n']==16 for s in summaries) else summaries[0]['pilot_n']
    watchdog=2 if any(s['watchdog']==2 for s in summaries) else summaries[0]['watchdog']
    cache={}
    def data(s):
        key=s['trace_id']
        if key not in cache:cache[key]=rows(root/'confirm/traces'/key/'rounds.csv')
        return cache[key]
    def pick(a,sc,method):
        return sorted([s for s in summaries if s['thresholds'][1]==a and s['scenario']==sc and s['method']==method
            and s['pilot_n']==pilot and s['watchdog']==watchdog and s['status']=='completed'],key=lambda s:s['replicate'])
    def envelope(ax,rr,key,color,label,scale=1):
        v=np.array([[float(r[key])*scale for r in data(s)] for s in rr]);x=np.arange(1,v.shape[1]+1)
        ax.fill_between(x,v.min(0),v.max(0),color=color,alpha=.12,linewidth=0)
        ax.plot(x,np.median(v,axis=0),color=color,lw=1.5,label=label)
    methods=[('no_reset','No reset',colors[0]),('declared_reset','Declared reset',colors[1]),('detected_reset','Detected reset',colors[2])]
    margin_summary=[]
    for a in sorted({s['thresholds'][1] for s in summaries}):
        # Both stationary contexts, explicitly exposing actual queries and accuracy LCB.
        fig,axes=plt.subplots(4,2,figsize=(12,10),sharex='col')
        for col,sc in enumerate(('stationary_awgn','stationary_rayleigh')):
            rr=pick(a,sc,'no_reset')
            if not rr:continue
            ex=data(rr[0]);x=np.arange(1,len(ex)+1)
            axes[0,col].plot(x,[float(r['query_r']) for r in ex],color='#A5ADB4',lw=.6,label='Actual query R (run0)')
            envelope(axes[0,col],rr,'incumbent_r',colors[0],'Incumbent R')
            axes[0,col].plot(x,[float(r['reference_r']) if r['reference_r'] else np.nan for r in ex],'k--',lw=1,label='Posthoc grid R*')
            envelope(axes[1,col],rr,'safe_count',colors[2],'Conditional safe count')
            envelope(axes[2,col],rr,'accuracy',colors[0],'Actual query mean',100)
            axes[2,col].plot(x,[100*float(r['incumbent_gp_accuracy_lower']) for r in ex],color=colors[1],ls='--',lw=1,label='Incumbent GP LCB (run0)')
            axes[2,col].axhline(a*100,color='#AD3333',ls='--',lw=1)
            envelope(axes[3,col],rr,'psnr_db',colors[0],'Actual query PSNR')
            axes[3,col].axhline(rr[0]['thresholds'][0],color='#AD3333',ls='--',lw=1)
            axes[0,col].set_title(sc);axes[3,col].set_xlabel('Controller round')
            for ax in axes[:,col]:ax.legend(fontsize=7,loc='best')
        for ax,label in zip(axes[:,0],('R = c/96','GP safe count','Accuracy (%)','PSNR (dB)')):ax.set_ylabel(label)
        fig.suptitle(f'Stationary search | fixed accuracy {a*100:g}% | same matched profile',fontsize=13)
        fig.text(.5,.012,'Median/min-max across replays; GP LCB is run0. Raw accuracy needs sampling margin above the target. Guard safety uses offline qualification.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.04,1,.95]);finish(fig,f'03_stationary_A{a*100:g}')
        for sc in ('awgn_to_rayleigh','channel_roundtrip'):
            fig,axes=plt.subplots(4,1,figsize=(11.8,9),sharex=True)
            any_rows=False;first=None
            for method,label,color in methods:
                rr=pick(a,sc,method)
                if not rr:continue
                any_rows=True;first=rr[0]
                for ax,key,scale in zip(axes,('incumbent_r','psnr_db','accuracy','incumbent_gp_accuracy_lower'),(1,1,100,100)):
                    envelope(ax,rr,key,color,label,scale)
                for s in rr:
                    dd=data(s);direct=[r for r in dd if r['selected_direct_gp_safe']=='True' and r['selected_prequalified_guard']!='True']
                    margin_summary.append(dict(accuracy_threshold=a,scenario=sc,method=method,replicate=s['replicate'],
                        direct_non_guard_queries=len(direct),accuracy_binding_queries=sum(r['binding_constraint_before']=='accuracy' for r in direct),
                        actual_accuracy_median_slack_pp=st.median(float(r['accuracy_margin_pp']) for r in dd),
                        accuracy_violations=sum(r['accuracy_violation']=='True' for r in dd),
                        psnr_violations=sum(r['psnr_violation']=='True' for r in dd)))
            if not any_rows:plt.close(fig);continue
            ex=data(first);clock=0
            for n,ctx in first['schedule']:
                if ctx.startswith('rayleigh'):
                    for ax in axes:ax.axvspan(clock+.5,clock+n+.5,color='#8997A3',alpha=.10)
                if clock:
                    for ax in axes:ax.axvline(clock+.5,color='#8997A3',ls=':',lw=1)
                clock+=n
            axes[0].plot(np.arange(1,len(ex)+1),[float(r['reference_r']) if r['reference_r'] else np.nan for r in ex],'k--',lw=1,label='Posthoc R*')
            axes[1].axhline(first['thresholds'][0],color='#AD3333',ls='--',lw=1)
            for ax in axes[2:]:ax.axhline(a*100,color='#AD3333',ls='--',lw=1)
            for ax,label in zip(axes,('Incumbent R','Query PSNR (dB)','Query accuracy (%)','Incumbent GP accuracy LCB (%)')):ax.set_ylabel(label)
            axes[0].legend(ncol=4,fontsize=7);axes[-1].set_xlabel('Controller round')
            fig.suptitle(f'{sc} | nominal SNR fixed | accuracy target {a*100:g}% | watchdog{watchdog}',fontsize=12)
            fig.text(.5,.012,'All replays shown as median/min-max. No-reset is a nonstationary failure baseline; violation counts are not hidden.',ha='center',fontsize=8)
            fig.tight_layout(rect=[0,.04,1,.95]);finish(fig,f'04_{sc}_A{a*100:g}')
    csvout(margin_summary,root/'accuracy_binding_summary.csv')
    # Matched target comparison includes failures and guard-only outcomes.
    targets=sorted({s['thresholds'][1] for s in summaries});fig,axes=plt.subplots(1,2,figsize=(11.7,5.7))
    width=.22;xx=np.arange(len(targets))
    for i,(method,label,color) in enumerate(methods):
        cert=[];bad=[]
        for a in targets:
            rr=pick(a,'awgn_to_rayleigh',method)
            scheduled=[s for s in summaries if s['thresholds'][1]==a and s['scenario']=='awgn_to_rayleigh'
                and s['method']==method and s['pilot_n']==pilot and s['watchdog']==watchdog]
            cert.append(sum(s['recommendation_status']=='certified_lower_r' for s in rr)/max(1,len(scheduled)))
            exposure=sum(s['rounds'] for s in rr)
            bad.append(sum(s['violations'] for s in rr)/exposure if exposure else np.nan)
        b=axes[0].bar(xx+(i-1)*width,cert,width,color=color,label=label)
        axes[1].bar(xx+(i-1)*width,np.array(bad)*100,width,color=color,label=label)
    for ax in axes:ax.set_xticks(xx,[f'{a*100:g}%' for a in targets]);ax.set_xlabel('Fixed accuracy target');ax.legend(fontsize=7)
    axes[0].set_ylabel('Lower-R final audit pass fraction');axes[0].set_ylim(0,1.1)
    axes[1].set_ylabel('Raw QoS-violating rounds (%)')
    fig.suptitle('Matched profile: baseline vs selected accuracy vs 79% anchor',fontsize=12)
    fig.text(.5,.015,'AWGN -> Rayleigh. Final audit is once per terminal proposal. Guard-infeasible cases remain in comparison_table.csv.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.92]);finish(fig,'05_matched_accuracy_outcomes')
    # Stored posterior snapshots for the actual selected target, if one exists.
    if chosen:
        from v80_plot import posterior
        rr=pick(chosen['accuracy'],'stationary_awgn','no_reset')
        if rr:
            path=root/'confirm/traces'/rr[0]['trace_id']/'posterior_snapshots.json'
            if path.exists():posterior(read(path),out/'06_selected_accuracy_posterior.png',
                ('SYNTHETIC FIXTURE - NOT NEURAL RESULTS | ' if synthetic else '')+'Selected accuracy target; stored posterior only')
    write(dict(figure_source='actual saved traces and DEV response grid; synthetic iff settings declares it',
        selected_accuracy=recommendation['accuracy'],shown_pilot_n=pilot,shown_watchdog=watchdog,
        thresholds_fixed_online=True,normalized_binding_units=dict(psnr_db=.5,accuracy_fraction=.01,latency_ms=1.)),root/'figure_scope.json')
