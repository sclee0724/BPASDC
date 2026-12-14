"""All-status summaries, fixed-replicate figures, no cosmetic smoothing."""
import collections
import csv
import json
from pathlib import Path
import statistics as st
import zipfile
import numpy as np
from v76_io import read,write
from v80_common import csvout


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def diagnostics(root):
    root=Path(root);target=root/'v80_diagnostics.zip';temp=root/'v80_diagnostics.tmp'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in ('.json','.csv','.png','.txt','.md'):continue
            if 'measurement_bank' in p.relative_to(root).parts:continue
            if p.name=='partial.json' and (p.parent/'summary.json').exists():continue
            z.write(p,p.relative_to(root).as_posix())
        home=Path(__file__).parent
        for p in sorted(home.glob('*.py')):z.write(p,'code/'+p.name)
    temp.replace(target);print('V80_DIAGNOSTICS',target,flush=True)
    return target


def _summary(root):
    data=[read(p) for p in sorted((root/'confirm/traces').glob('*/summary.json'))]
    groups=collections.defaultdict(list)
    for r in data:
        k=(tuple(r['thresholds']),r['candidate']['prior'],r['candidate']['name'],
           r['watchdog'],r['pilot_n'],r['scenario'],r['method'])
        groups[k].append(r)
    out=[]
    for (qos,prior,name,watchdog,pilot,scenario,method),rr in groups.items():
        done=[r for r in rr if r['status']=='completed']
        row=dict(psnr=qos[0],accuracy=qos[1],delay=qos[2],prior=prior,candidate=name,
            watchdog=watchdog,pilot_n=pilot,scenario=scenario,method=method,scheduled=len(rr),completed=len(done),
            recommendation_statuses=dict(collections.Counter(r['recommendation_status'] for r in rr)))
        if done:
            recommended=[r['recommended_r'] for r in done if r['recommended_r'] is not None]
            row.update(raw_violations=sum(r['violations'] for r in done),exposure_rounds=sum(r['rounds'] for r in done),
                later_violations=sum(r['later_violations'] for r in done),
                mean_query_r=st.mean(r['mean_query_r'] for r in done),
                mean_final_online_r=st.mean(r['final_r'] for r in done),
                recommended_r_mean=st.mean(recommended) if recommended else None,
                terminal_stable=sum(r['terminal_stable'] for r in done),
                guard_only_detector=sum(r['detector_guard_only'] for r in done),
                mean_alarm_count=st.mean(r['alarm_count'] for r in done),
                mean_reset_count=st.mean(r['reset_count'] for r in done))
        out.append(row)
    csvout(out,root/'comparison_table.csv')
    return data,out


def posterior(snapshots,path,title):
    import matplotlib.pyplot as plt
    chosen=[s for s in snapshots if s['round'] in (1,5,10,20)]
    if not chosen:return
    fig,axes=plt.subplots(2,len(chosen),figsize=(3.2*len(chosen),6),squeeze=False,sharex=True,sharey='row')
    for col,s in enumerate(chosen):
        ix=[i for i,k in enumerate(s['keys']) if k.endswith('_quality')]
        rates=np.array([int(s['keys'][i].split('_')[0][1:])/96 for i in ix])
        safe=np.array(s['safe'])[ix];expand=np.array(s['expanders'])[ix]
        for metric,ax in enumerate(axes[:,col]):
            threshold=s['thresholds'][metric]
            mean=np.array(s['mean'])[ix,metric]-threshold
            lower=np.array(s['lower'])[ix,metric]-threshold;upper=np.array(s['upper'])[ix,metric]-threshold
            ax.fill_between(rates,lower,upper,alpha=.2)
            ax.plot(rates,mean,color='#2873a6')
            ax.scatter(rates[safe],mean[safe],color='#248466',s=15)
            ax.scatter(rates[expand],mean[expand],color='#db741c',s=22,marker='x')
            ax.axhline(0,color='#ad3333',ls='--',lw=1)
            ax.grid(alpha=.2)
        axes[0,col].set_title('round '+str(s['round'])+'\n'+s.get('context_for_audit_only',''))
        axes[1,col].set_xlabel('R=c/96, quality slice')
    axes[0,0].set_ylabel('PSNR margin (dB)');axes[1,0].set_ylabel('Accuracy margin')
    fig.suptitle(title+'\nGP mean/bounds; green=safe, orange x=potential expander; no true curve assumed',fontsize=10)
    fig.tight_layout(rect=[0,0,1,.91]);fig.savefig(path,dpi=160,bbox_inches='tight',pad_inches=.15);plt.close(fig)


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    selection_path=root/'selection_lock.json'
    if selection_path.exists():
        selected_lock=read(selection_path)
        csvout([dict(thresholds=r['thresholds'],prior=r['prior'],candidate=r['name'],qualified=r['qualified'],
            length=r['candidate']['length'],acquisition=r['candidate']['acquisition'],
            lipschitz=r['candidate']['lipschitz'],explore_fraction=r['candidate']['explore_fraction'],
            development_watchdog=r['watchdog'],check_later_violation_rate=r['later_violation_rate'],
            check_stable_phase_fraction=r['stable_phase_fraction'],check_mean_query_r=r['mean_query_r'])
            for r in selected_lock['selected']],root/'selected_settings.csv')
        thresholds=list(dict.fromkeys(tuple(r['thresholds']) for r in selected_lock['screening']))
        fig,axes=plt.subplots(1,len(thresholds),figsize=(max(7,6*len(thresholds)),4.8),squeeze=False)
        image=None
        for ax,qos in zip(axes[0],thresholds):
            rr=[r for r in selected_lock['screening'] if tuple(r['thresholds'])==qos and r['completed']>0]
            for prior,marker in (('cold','o'),('paired','^')):
                group=[r for r in rr if r['prior']==prior]
                if group:
                    image=ax.scatter([r['mean_query_r'] for r in group],[r['stable_phase_fraction'] for r in group],
                        c=[r['later_violation_rate'] for r in group],cmap='viridis_r',vmin=0,vmax=.03,
                        marker=marker,s=45,label=prior,edgecolors='#333333',linewidths=.5)
            winners={r['name'] for r in selected_lock['selected'] if tuple(r['thresholds'])==qos}
            for r in rr:
                if r['name'] in winners:
                    ax.scatter([r['mean_query_r']],[r['stable_phase_fraction']],facecolors='none',edgecolors='#db741c',s=150,lw=1.8)
            if not rr:ax.text(.5,.5,'No certified seed in this QoS setting',ha='center',transform=ax.transAxes)
            ax.set_title(f'P{qos[0]:g} / A{qos[1]:.2f} / D{qos[2]:g}')
            ax.set_xlabel('Mean queried R (smaller is better)');ax.set_ylabel('Stable near-grid-optimal phases')
            ax.set_ylim(-.05,1.08);ax.grid(alpha=.2)
            if rr:ax.legend(fontsize=8)
        fig.suptitle('Development screening (not confirmation)\nOrange rings: selected after separate dev-check',fontsize=11)
        fig.subplots_adjust(top=.76,bottom=.17,right=.83,wspace=.3)
        if image is not None:
            color_axis=fig.add_axes([.87,.20,.025,.53])
            colorbar=fig.colorbar(image,cax=color_axis)
            colorbar.set_label('Later violation fraction\n(color capped at .03)',fontsize=8)
        fig.savefig(out/'development_tradeoff.png',dpi=160,bbox_inches='tight',pad_inches=.15);plt.close(fig)
    if not (root/'confirm/traces').exists():return
    data,summary=_summary(root)
    phases=[]
    for row in data:
        if row['status']=='completed':
            for phase in row['phases']:
                phases.append(dict(trace_id=row['trace_id'],candidate=row['candidate']['name'],
                    prior=row['candidate']['prior'],thresholds=row['thresholds'],method=row['method'],
                    watchdog=row['watchdog'],pilot_n=row['pilot_n'],replicate=row['replicate'],**phase))
    csvout(phases,root/'phase_table.csv')
    if not data:return
    settings=read(root/'settings.json');snr=settings['nominal_snr'];kind=settings['source_kind']
    colors={'no_reset':'#2873a6','declared_reset':'#db741c','detected_reset':'#248466'}
    methods=list(colors)
    # Every declared QoS/prior/watchdog is visible, not just the best-looking run.
    groups=collections.defaultdict(list)
    preferred=16 if any(r['pilot_n']==16 for r in data) else data[0]['pilot_n']
    for r in data:
        if r['pilot_n']!=preferred or r['scenario'] not in ('awgn_to_rayleigh','channel_roundtrip'):continue
        key=(tuple(r['thresholds']),r['candidate']['prior'],r['watchdog'],r['scenario'])
        groups[key].append(r)
    figures=[]
    for (qos,prior,watchdog,scenario),rr in groups.items():
        fig,axes=plt.subplots(4,1,figsize=(11.5,10),sharex=True)
        for method in methods:
            matching=sorted([r for r in rr if r['method']==method],key=lambda r:r['replicate'])
            done=[r for r in matching if r['status']=='completed']
            if not done:continue
            arrays=[]
            for r in done:
                records=rows(root/'confirm/traces'/r['trace_id']/'rounds.csv')
                arrays.append(records)
            clock=np.arange(1,len(arrays[0])+1)
            for ax,key,scale in zip(axes,('incumbent_r','safe_count','psnr_db','accuracy'),(1,1,1,100)):
                values=np.array([[float(row[key])*scale for row in records] for records in arrays])
                ax.fill_between(clock,values.min(0),values.max(0),color=colors[method],alpha=.10,linewidth=0)
                ax.plot(clock,np.median(values,0),color=colors[method],label=method,lw=1.6)
            if method=='declared_reset':
                reference=[float(row['reference_r']) if row['reference_r'] else np.nan for row in arrays[0]]
                axes[0].plot(clock,reference,'k--',lw=1,label='posthoc finite-grid R*')
                if done[0]['recommended_r'] is not None:
                    axes[0].scatter([clock[-1]],[done[0]['recommended_r']],marker='D',color=colors[method],s=35)
                snap=root/'confirm/traces'/done[0]['trace_id']/'posterior_snapshots.json'
                if snap.exists() and scenario=='awgn_to_rayleigh':
                    posterior(read(snap),out/f'posterior_P{qos[0]:g}_A{qos[1]:g}_{prior}_w{watchdog}.png',
                              f'{kind} | {snr:g} dB constant | {done[0]["candidate"]["name"]} | replicate0')
        schedule=rr[0]['schedule'];start=0
        for i,(n,context) in enumerate(schedule):
            if i:
                for ax in axes:ax.axvline(start+.5,color='#777777',ls=':',lw=1)
            if context.startswith('rayleigh'):
                for ax in axes:ax.axvspan(start+.5,start+n+.5,color='#b8c2cc',alpha=.14)
            start+=n
        axes[0].set_ylabel('Online incumbent R');axes[1].set_ylabel('Conditional safe actions')
        axes[2].set_ylabel('Queried PSNR (dB)');axes[3].set_ylabel('Queried accuracy (%)')
        axes[2].axhline(qos[0],color='#ad3333',ls='--');axes[3].axhline(qos[1]*100,color='#ad3333',ls='--')
        axes[3].set_xlabel('Controller round')
        for ax in axes:ax.grid(alpha=.2)
        handles,labels=axes[0].get_legend_handles_labels()
        if handles:fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.925),ncol=4,fontsize=8)
        else:axes[0].text(.5,.5,'No certified robust seed: all cases retained in tables',ha='center',transform=axes[0].transAxes)
        fig.suptitle(f'Channel TYPE shift, nominal SNR={snr:g} dB CONSTANT | {scenario}\n'
            f'P{qos[0]:g}/A{qos[1]:.2f}/D{qos[2]:g} | {prior} | watchdog={watchdog} | packet CQIs={preferred}',fontsize=12)
        fig.text(.5,.025,f'{kind}; median and min-max across all repeats, not confidence intervals. '
            'Diamond=replicate0 final audited recommendation. Same fixed prior in each matched pair.',ha='center',fontsize=8)
        fig.subplots_adjust(top=.86,bottom=.08,hspace=.18)
        name=f'{scenario}_P{qos[0]:g}_A{qos[1]:g}_{prior}_w{watchdog}.png'
        fig.savefig(out/name,dpi=160,bbox_inches='tight',pad_inches=.15);plt.close(fig);figures.append(name)
    # A complete per-setting table is the main result; plotting does not select a
    # winning threshold, repeated run, or a final-audit-passing subset.
    write(dict(source_kind=kind,nominal_snr=snr,figures=figures,
        example_rule='all declared QoS/prior/watchdogs; all repeats; CQI16 if declared',
        missing_seed_cases_kept=True,final_audit_failures_kept=True,
        bounds_note='empirical GP bounds, no distribution-free guarantee'),out/'scope.json')
    text='V80 channel-type-only study\nNominal SNR is fixed at '+str(snr)+' dB.\n'
    text+='Data: '+kind+'. Five/ten replays do not mean independently trained models.\n'
    text+='No-reset / declared-reset / detected-reset share one initial prior and selected profile.\n'
    text+='Watchdog0/2 use the SAME profiles; only the declared development watchdog was tuned.\n'
    text+='Final: GP beta3.8 candidate, one separate audit beta3.2; failed audit means abstention.\n'
    text+='See comparison_table.csv for all thresholds, infeasible guards and seed-only/abstained cases.\n'
    text+='The Lipschitz variant follows the paper safe-set/expander formulas, but retains the current rate/mode GP and empirical noise model.\n'
    text+='It is not the full 15-dimensional paper implementation, and L values are unproven operational assumptions.\n'
    (root/'RESULT_SCOPE.txt').write_text(text,encoding='utf-8')
