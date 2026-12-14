"""Actual channel loss versus control recovery; retain every prespecified case."""
import collections,csv,json,statistics as st,zipfile
from pathlib import Path
import numpy as np
from v76_io import read,write
from v80_common import csvout,context_at
from v85_results import truth
from v88_bank import load_bank,synthetic_view
from v80_bank import BankView


def recovery_start(rows,window=5):
    return next((i for i in range(max(0,len(rows)-window+1)) if not any(truth(r['raw_violation']) for r in rows[i:i+window])),None)


def diagnostics(root):
    root=Path(root);target=root/'v88_diagnostics.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==target or p.suffix in ('.npz','.pt','.pth','.pyc','.zip') or p.name in ('.run.lock','partial.json'):continue
            z.write(p,p.relative_to(root))


def collect(root,figures=True,archive=True):
    root=Path(root);settings=read(root/'suite_settings.json');cases=read(root/'case_plan.json')
    difficulty=read(root/'DEV_difficulty.json');all_rows=[];events=[];trajectories=[];bank_cache={}
    for case in cases:
        out=Path(case['output']);audit=read(out/'audit_v87.json')
        if audit['errors']:raise ValueError('Child accounting audit failed: '+case['case'])
        key=(case['snr'],case['bank'],case['synthetic'])
        if key not in bank_cache:
            bank_cache[key]=synthetic_view(case['snr']) if case['synthetic'] else BankView(load_bank(case['bank']),case['snr'])
        bank=bank_cache[key]
        for path in sorted(out.glob('confirm/traces/*/summary.json')):
            s=read(path);rows=[]
            if path.with_name('rounds.csv').exists():
                with path.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
            common=dict(case=case['case'],snr=case['snr'],profile=case['profile'],psnr=case['psnr'],accuracy=case['accuracy'],
                scenario=s['scenario'],method=s['method'],replicate=s['replicate'],status=s['status'])
            all_rows.append(dict(common,rounds=len(rows),scheduled_rounds=sum(n for n,c in s['schedule']),
                mean_R=st.mean(float(r['query_r']) for r in rows) if rows else None,
                violations=sum(truth(r['raw_violation']) for r in rows),
                final_audit_passed=s.get('recommendation_status','').startswith('certified'),
                proposal_R=s.get('proposal',{}).get('r'),final_R=s.get('final_r')))
            clock=0;previous=s['schedule'][0][1]
            for phase,(n,ctx) in enumerate(s['schedule']):
                if ctx!=previous and clock<len(rows):
                    pre=rows[clock-1];segment=rows[clock:clock+n];action=pre['action']
                    a=bank.average(previous,action,'confirm')['values'].mean(0)
                    b=bank.average(ctx,action,'confirm')['values'].mean(0)
                    restored=recovery_start(segment)
                    events.append(dict(common,change_round=clock+1,previous_context=previous,new_context=ctx,pre_action=action,
                        pre_R=float(pre['query_r']),post_last_R=float(segment[-1]['query_r']),
                        same_R_psnr_loss=float(a[0]-b[0]),same_R_accuracy_loss_pp=100*float(a[1]-b[1]),
                        first_changed_psnr=float(segment[0]['psnr_db']),first_changed_accuracy=float(segment[0]['accuracy']),
                        recovery5_start_delay=restored,recovery5_confirmation_delay=restored+4 if restored is not None else None,
                        post_violations=sum(truth(r['raw_violation']) for r in segment),
                        post_max_R_queries=sum(float(r['query_r'])==.5 for r in segment),
                        normalized_quality_deficit=sum(max(0.,case['psnr']-float(r['psnr_db']))/.5+
                            max(0.,case['accuracy']-float(r['accuracy']))/.02 for r in segment),
                        post_actual_rounds=len(segment),post_scheduled_rounds=n,
                        scope='Same-R losses: posthoc paired cached-draw average; recovery: actual queried trace'))
                previous=ctx;clock+=n
            if s['replicate']==0 and rows and s['scenario'] in ('awgn_to_rayleigh','channel_roundtrip'):
                trajectories.append((case,s,rows,bank))
    groups=collections.defaultdict(list)
    for r in all_rows:groups[(r['case'],r['scenario'],r['method'])].append(r)
    aggregate=[]
    for (case,scenario,method),rr in sorted(groups.items()):
        actual=[r for r in rr if r['rounds']]
        aggregate.append(dict(case=case,snr=rr[0]['snr'],profile=rr[0]['profile'],scenario=scenario,method=method,
            planned=len(rr),completed=sum(r['status']=='completed' for r in rr),not_started=sum(r['rounds']==0 for r in rr),
            abstained=sum(r['status']=='abstained_no_eligible_action' for r in rr),actual_rounds=sum(r['rounds'] for r in rr),
            mean_R=st.mean(r['mean_R'] for r in actual) if actual else None,
            violations=sum(r['violations'] for r in rr),final_audit_passes=sum(r['final_audit_passed'] for r in rr)))
    csvout(all_rows,root/'all_confirmation.csv');csvout(events,root/'shift_metrics.csv');csvout(aggregate,root/'comparison.csv')
    write(dict(rows=all_rows,events=events,aggregate=aggregate),root/'suite_results.json')
    if figures:render(root,settings,cases,difficulty,events,trajectories)
    if archive:diagnostics(root)
    print('V88_RESULTS',len(all_rows),'confirmation cases,',len(events),'observed shifts',root,flush=True)


def render(root,settings,cases,difficulty,events,trajectories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.14,'svg.fonttype':'path'})
    colors={'no_reset':'#2873a6','detected_reset':'#dc761e'};names={'no_reset':'No reset','detected_reset':'Detected reset'}
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(out/(name+'.'+ext),dpi=160,bbox_inches='tight')
        plt.close(fig)
    grouped=collections.defaultdict(list)
    for case,s,rows,bank in trajectories:grouped[(case['case'],s['scenario'])].append((case,s,rows,bank))
    for (ident,scenario),records in sorted(grouped.items()):
        fig,axes=plt.subplots(3,1,figsize=(12,7.4),sharex=True)
        for case,s,rows,bank in records:
            for ax,column,mult in zip(axes,('query_r','psnr_db','accuracy'),(1,1,100)):
                ax.plot([int(r['round']) for r in rows],[mult*float(r[column]) for r in rows],lw=1.25,color=colors[s['method']],label=names[s['method']])
        case,s,rows,bank=next((r for r in records if r[1]['method']=='no_reset'),records[0])
        start=s['schedule'][0][0]
        if len(rows)>start:
            action=rows[start-1]['action'];xx=[];vv=[]
            for t in range(start-1,sum(n for n,c in s['schedule'])):
                sample=bank.get(context_at(s['schedule'],t),action,t,s['seed'],'confirm',16)
                xx.append(t+1);vv.append([int(action.split('_')[0][1:])/96,*sample['values'].mean(0)])
            for ax,j,scale in zip(axes,(0,1,2),(1,1,100)):
                ax.plot(xx,[v[j]*scale for v in vv],color='#70777d',ls='--',lw=1.,label='Fixed pre-shift R (diagnostic)')
        for ax,label in zip(axes,('Actual transmitted R','PSNR (dB)','Accuracy (%)')):ax.set_ylabel(label)
        for ax,value,label in [(axes[1],case['psnr'],f"{case['psnr']:g} dB"),(axes[2],100*case['accuracy'],f"{100*case['accuracy']:g}%")]:
            ax.axhline(value,color='#b13b3b',ls=':',lw=1);ax.text(1.01,value,label,transform=ax.get_yaxis_transform(),va='center',fontsize=9,color='#b13b3b')
        clock=0
        for n,ctx in s['schedule']:
            if clock:
                for ax in axes:ax.axvline(clock+.5,ls=':',color='#777777',lw=.8)
            axes[0].text(clock+n/2,1.04,ctx,ha='center',fontsize=9,transform=axes[0].get_xaxis_transform());clock+=n
        axes[-1].set_xlabel('Controller round');axes[-1].set_xlim(.5,clock+.5)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False,fontsize=9)
        fig.suptitle(f'V88 | {ident} | {scenario}',fontsize=14,y=.99)
        note='ANALYTIC FIXTURE' if case['synthetic'] else 'FROZEN NEURAL BANK'
        fig.text(.5,.015,note+' | run 0, all observed rounds | gray: posthoc fixed-action comparison, never policy input',ha='center',fontsize=8)
        fig.subplots_adjust(top=.83,bottom=.10,left=.09,right=.88,hspace=.22);save(fig,f'trajectory_{ident}_{scenario}')
    snrs=settings['snrs'];profiles=[p[0] for p in settings['profiles']]
    lookup={(r['snr'],r['profile']):r for r in difficulty}
    fig,axes=plt.subplots(1,3,figsize=(14,4.7))
    shared_recovery_max=max([1.]+[float(e['recovery5_start_delay']) for e in events if e['recovery5_start_delay'] is not None])
    for ax,metric in zip(axes,('physical','no_reset','detected_reset')):
        values=np.full((len(snrs),len(profiles)),np.nan)
        for i,snr in enumerate(snrs):
            for j,profile in enumerate(profiles):
                diag=lookup[(snr,profile)]
                if metric=='physical':values[i,j]=diag['same_R_psnr_loss']
                else:
                    rr=[r for r in events if r['snr']==snr and r['profile']==profile and r['method']==metric and r['scenario']=='awgn_to_rayleigh' and r['recovery5_start_delay'] is not None]
                    if rr:values[i,j]=st.mean(r['recovery5_start_delay'] for r in rr)
        im=ax.imshow(np.ma.masked_invalid(values),cmap='YlOrRd',aspect='auto',vmin=0,
            vmax=None if metric=='physical' else shared_recovery_max)
        for i in range(len(snrs)):
            for j in range(len(profiles)):
                v=values[i,j]
                if metric=='physical':
                    suffix='*' if not lookup[(snrs[i],profiles[j])]['guard_passed'] else ''
                    label=f'{v:.1f}{suffix}' if np.isfinite(v) else 'N/A'
                else:
                    count=sum(e['snr']==snrs[i] and e['profile']==profiles[j] and e['method']==metric and
                        e['scenario']=='awgn_to_rayleigh' and e['recovery5_start_delay'] is not None for e in events)
                    label=(f'{v:.1f}\n{count}/{settings["args"]["runs"]}' if np.isfinite(v) else 'N/A')
                ax.text(j,i,label,ha='center',va='center',fontsize=8)
        ax.set_xticks(range(len(profiles)),[p.replace('_','/') for p in profiles],rotation=38,ha='right',fontsize=8)
        ax.set_yticks(range(len(snrs)),[f'{s:g} dB' for s in snrs]);ax.grid(False)
        ax.set_title('DEV same-R PSNR loss (dB)' if metric=='physical' else names[metric]+' recovery5 start (rounds)',fontsize=10)
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    fig.suptitle('Physical shift severity versus observed control recovery',fontsize=14,y=.98)
    label='ANALYTIC FIXTURE' if settings['args']['synthetic'] else 'FROZEN NEURAL BANK'
    fig.text(.5,.015,label+' | * no safe seed. Recovery: mean among recovered; recovered/planned below. N/A includes not-started/unrecovered.',ha='center',fontsize=8)
    fig.subplots_adjust(top=.84,bottom=.25,wspace=.42);save(fig,'overview_severity_and_recovery')
