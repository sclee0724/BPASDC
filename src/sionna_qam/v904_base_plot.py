"""Scientific plots of actual sequential queries and saved GP posteriors."""
from pathlib import Path
import collections
import csv
import zipfile
import numpy as np
from v76_io import read


COLORS = {'no_reset': '#2878a5', 'reset': '#db7625'}
NAMES = {'no_reset': 'No reset', 'reset': 'Reset'}


def diagnostics(root):
    root = Path(root); target = root/'v904_diagnostics.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p == target or p.suffix in ('.pt','.pth','.npz','.zip','.pyc') or p.name in ('.run.lock','partial.json'): continue
            z.write(p,p.relative_to(root))
    return target


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root); settings = read(root/'settings.json'); out = root/'figures'; out.mkdir(exist_ok=True)
    fixture = settings['execution'] != 'actual_neural_per_query'
    version = settings.get('version','90.4')
    acc = settings.get('operating_accuracy_bounds')
    margin = f" | Acc beta GP {acc['gp']:g}, confirm {acc['empirical']:g}" if acc else ''
    label = 'ANALYTIC FIXTURE - NOT NEURAL RESULTS' if fixture else 'FRESH ONLINE NEURAL INFERENCE - NO QoS BANK'
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
        'grid.alpha':.15,'svg.fonttype':'path','font.size':10})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(out/(name+'.'+ext),dpi=155,bbox_inches='tight')
        plt.close(fig)
    records = []; groups = collections.defaultdict(list)
    for p in sorted((root/'traces').glob('*/summary.json')):
        s = read(p); rr = []
        if p.with_name('rounds.csv').exists():
            with p.with_name('rounds.csv').open(encoding='utf-8-sig') as f: rr=list(csv.DictReader(f))
        records.append((s,rr,p))
        groups[(s['finisher'],s['snr'],s['profile'],s['scenario'])].append((s,rr,p))
    for (variant,snr,profile,scenario), data in sorted(groups.items()):
        if not any(rr for s,rr,p in data): continue
        fig,axes=plt.subplots(4,1,figsize=(11.5,9.4),sharex=True)
        s0=data[0][0]; pth,ath,dth=s0['thresholds']
        for method in NAMES:
            chosen=[(s,rr) for s,rr,p in data if s['method']==method and rr]
            if not chosen: continue
            n=max(len(rr) for s,rr in chosen)
            for ax,column,scale in zip(axes,('query_r','safe_count','psnr_db','accuracy'),(1,1,1,100)):
                a=np.full((len(chosen),n),np.nan)
                for i,(s,rr) in enumerate(chosen): a[i,:len(rr)]=[float(r[column])*scale for r in rr]
                x=np.arange(1,n+1)
                ax.fill_between(x,np.nanmin(a,axis=0),np.nanmax(a,axis=0),color=COLORS[method],alpha=.12,linewidth=0)
                ax.plot(x,np.nanmean(a,axis=0),color=COLORS[method],lw=1.55,label=NAMES[method])
        axes[2].axhline(pth,color='#b83f42',ls='--',lw=1)
        axes[3].axhline(100*ath,color='#b83f42',ls='--',lw=1)
        for ax,title in zip(axes,('Actual transmitted R','Eligible candidates','Measured PSNR (dB)','Measured accuracy (%)')):ax.set_ylabel(title)
        clock=0
        for n,ctx in s0['schedule']:
            if clock:
                for ax in axes:ax.axvline(clock+.5,color='#68747c',ls=':',lw=1)
            axes[0].text(clock+n/2,1.03,ctx,transform=axes[0].get_xaxis_transform(),ha='center',fontsize=9)
            clock+=n
        axes[-1].set_xlim(.5,clock+.5);axes[-1].set_xlabel('Controller round')
        h,l=axes[0].get_legend_handles_labels()
        fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.955),ncol=2,frameon=False)
        fig.suptitle(f'V{version} | {variant} | {snr:g} dB | {profile} | {scenario}{margin}',y=.99,fontsize=13)
        descriptions=[]
        for method in NAMES:
            chosen=[s for s,rr,p in data if s['method']==method]
            passed=sum(s.get('recommendation_status','').startswith('certified') for s in chosen)
            guard=sum(s.get('recommendation_status')=='certified_guard_only' for s in chosen)
            descriptions.append(f'{NAMES[method]}: audit {passed}/{len(chosen)}'+(f' ({guard} guard only)' if guard else ''))
        fig.text(.5,.041,' | '.join(descriptions),ha='center',fontsize=9)
        fig.text(.5,.015,label+' | mean and min-max of active paired runs; nonstarted/abstained cases remain in comparison.csv',ha='center',fontsize=8)
        fig.subplots_adjust(top=.865,bottom=.105,left=.12,right=.97,hspace=.20)
        prefix='exploration' if scenario.startswith('stationary') else 'shift'
        save(fig,f'{variant}_{prefix}_snr{snr:g}_{profile}_{scenario}')
    # Posterior progression uses a fixed decoder-mode projection. Different
    # decoder modes are never spliced into one function curve.
    for s,rr,p in records:
        if s['replicate']!=0 or s['method']!='no_reset' or not s['scenario'].startswith('stationary') or not rr:continue
        snapshots=read(p.with_name('posterior_snapshots.json'))
        if not snapshots:continue
        mode=collections.Counter(r['action'].split('_')[1] for r in rr).most_common(1)[0][0]
        targets=[1,5,20,len(rr)]
        chosen=[]
        for t in targets:
            snap=min(snapshots,key=lambda z:abs(z['round']-t))
            if snap['round'] not in [a['round'] for a in chosen]:chosen.append(snap)
        fig,axes=plt.subplots(3,len(chosen),figsize=(3.35*len(chosen),8.0),squeeze=False,sharex=True,sharey='row')
        pth,ath,dth=s['thresholds']
        for col,snap in enumerate(chosen):
            ids=[i for i,k in enumerate(snap['keys']) if k.endswith('_'+mode)]
            rates=np.array([int(snap['keys'][i].split('_')[0][1:])/96 for i in ids])
            mean=np.asarray(snap['mean'])[ids];lower=np.asarray(snap['lower'])[ids];upper=np.asarray(snap['upper'])[ids]
            safe=np.asarray(snap['safe'])[ids]
            for row,(metric,scale,threshold) in enumerate(((0,1,pth),(1,100,100*ath))):
                ax=axes[row,col]
                ax.fill_between(rates,scale*lower[:,metric],scale*upper[:,metric],color='#bdd7e8',alpha=.75)
                ax.plot(rates,scale*mean[:,metric],color='#286f9b',lw=1.5)
                ax.axhline(threshold,color='#b83f42',ls='--',lw=1)
                points=[r for r in rr[:snap['round']] if r['action'].endswith('_'+mode)]
                column='psnr_db' if row==0 else 'accuracy'
                ax.scatter([float(r['query_r']) for r in points],[scale*float(r[column]) for r in points],s=12,color='#27343c',zorder=4)
            lo=np.minimum.reduce([(lower[:,0]-pth)/.5,(lower[:,1]-ath)/.02,(dth-upper[:,2])/.3])
            hi=np.minimum.reduce([(upper[:,0]-pth)/.5,(upper[:,1]-ath)/.02,(dth-lower[:,2])/.3])
            ax=axes[2,col];ax.fill_between(rates,lo,hi,color='#bdd7e8',alpha=.7);ax.plot(rates,lo,color='#286f9b')
            ax.axhline(0,color='#b83f42',ls='--',lw=1)
            for r in rates[safe]:ax.axvspan(r-.45/96,r+.45/96,color='#6bb48f',alpha=.25,linewidth=0)
            ax.set_xlabel('R = c / 96');axes[0,col].set_title(f'After round {snap["round"]}')
        axes[0,0].set_ylabel('GP PSNR (dB)');axes[1,0].set_ylabel('GP accuracy (%)');axes[2,0].set_ylabel('Joint lower safety margin')
        fig.suptitle(f'Safe BO exploration | {s["snr"]:g} dB | {s["profile"]} | {s["scenario"]}',fontsize=13,y=.99)
        fig.text(.5,.043,f'Decoder mode: {mode} (most queried) | blue: GP mean / bounds; dots: queries in this mode; green: eligible candidates',ha='center',fontsize=8)
        fig.text(.5,.016,label+' | inferred bounds, not a measured full-grid ground truth or global-optimum proof',ha='center',fontsize=8)
        fig.subplots_adjust(top=.91,bottom=.11,left=.08,right=.98,wspace=.15,hspace=.20)
        save(fig,f'{s["finisher"]}_posterior_snr{s["snr"]:g}_{s["profile"]}_{s["scenario"]}')
    grid=root/'posthoc_transceiver_grid.csv'
    if grid.exists():
        with grid.open(encoding='utf-8-sig') as f:gg=list(csv.DictReader(f))
        snrs=sorted({float(r['snr']) for r in gg},reverse=True)
        fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
        palette=plt.get_cmap('tab10')
        for col,channel in enumerate(('awgn','rayleigh')):
            for i,snr in enumerate(snrs):
                points=sorted([r for r in gg if float(r['snr'])==snr and r['context']==f'{channel}{snr:g}' and r['mode']=='quality'],key=lambda r:float(r['r']))
                for ax,k,scale in ((axes[0,col],'psnr',1),(axes[1,col],'accuracy',100)):
                    ax.plot([float(r['r']) for r in points],[scale*float(r[k]) for r in points],marker='o',ms=3,lw=1.4,color=palette(i),label=f'{snr:g} dB')
            axes[0,col].set_title(channel);axes[1,col].set_xlabel('R = c / 96')
        axes[0,0].set_ylabel('PSNR (dB)');axes[1,0].set_ylabel('Accuracy (%)')
        h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.94),ncol=len(snrs),frameon=False)
        fig.suptitle('Posthoc transceiver measurements | quality decoder mode',y=.99,fontsize=14)
        fig.text(.5,.02,label+' | separate 250-image role, measured AFTER all control traces; never used to select R',ha='center',fontsize=8)
        fig.subplots_adjust(top=.84,bottom=.11,hspace=.20,wspace=.22)
        save(fig,'posthoc_transceiver_quality')
    # A complete-status overview remains available even when every trace is infeasible.
    status=read(root/'audit_v90.json')
    fig,ax=plt.subplots(figsize=(9,3.5));ax.axis('off')
    lines=[label,f'Traces: {status["traces"]}; checked control rounds: {status["checked_rounds"]}',
        'Trace outcomes: '+str(status['statuses']),'Final recommendation outcomes: '+str(status['recommendations']),
        'Completed rounds, mean-QoS recovery, and a certified lower-R final recommendation are separate outcomes.']
    ax.text(.02,.95,'\n\n'.join(lines),va='top',fontsize=10,wrap=True)
    save(fig,'all_case_outcomes')
