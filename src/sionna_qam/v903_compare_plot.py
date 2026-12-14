"""Paired fresh baseline/repeated-max/diverse-seed comparisons."""
from pathlib import Path
import collections,csv
import numpy as np
from v76_io import read


def render_comparison(root):
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    groups=collections.defaultdict(list)
    for p in sorted((root/'traces').glob('*/summary.json')):
        s=read(p);rr=[]
        if p.with_name('rounds.csv').exists():
            with p.with_name('rounds.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        groups[(s['snr'],s['profile'],s['scenario'])].append((s,rr))
    labels={'baseline':'Original: maximum-R seeds','max_repeat':'Equal query budget: max-R repeats','diverse':'Fixed high-R diverse safe seeds'}
    settings=read(root/'settings.json');fixture=settings['execution']!='actual_neural_per_query'
    for (snr,profile,scenario),records in sorted(groups.items()):
        variants=[v for v in labels if any(s['initialization_variant']==v for s,rr in records)]
        fig,axes=plt.subplots(3,len(variants),figsize=(5*len(variants),8.2),squeeze=False,sharex=True,sharey='row')
        targets=records[0][0]['thresholds'];schedule=records[0][0]['schedule'];n=sum(x for x,c in schedule)
        for col,variant in enumerate(variants):
            notes=[]
            for method,color in [('no_reset','#2878a5'),('reset','#db7625')]:
                selected=[(s,rr) for s,rr in records if s['initialization_variant']==variant and s['method']==method]
                active=[rr for s,rr in selected if rr]
                for row,(key,scale) in enumerate([('query_r',1),('psnr_db',1),('accuracy',100)]):
                    if not active:continue
                    yy=np.full((len(active),n),np.nan)
                    for i,rr in enumerate(active):yy[i,:len(rr)]=[scale*float(v[key]) for v in rr]
                    x=np.arange(1,n+1);valid=np.isfinite(yy).any(0)
                    axes[row,col].plot(x[valid],np.nanmean(yy[:,valid],axis=0),color=color,lw=1.5,label='No reset' if method=='no_reset' else 'Reset')
                    axes[row,col].fill_between(x[valid],np.nanmin(yy[:,valid],axis=0),np.nanmax(yy[:,valid],axis=0),color=color,alpha=.12,linewidth=0)
                low=sum(s['recommendation_status']=='certified_lower_r' for s,rr in selected)
                guard=sum(s['recommendation_status']=='certified_guard_only' for s,rr in selected)
                beyond=sum(s.get('audited_recommendation_below_initial_seeds',False) for s,rr in selected)
                notes.append(f'{method}: beyond-seed audit {beyond}/{len(selected)}; max-R guard {guard}')
            axes[0,col].set_title(labels[variant],fontsize=11,pad=22)
            axes[0,col].set_ylim(.08,.525);axes[1,col].axhline(targets[0],color='#b83f42',ls='--',lw=1)
            axes[2,col].axhline(100*targets[1],color='#b83f42',ls='--',lw=1)
            clock=0
            for length,context in schedule:
                if clock:
                    for ax in axes[:,col]:ax.axvline(clock+.5,color='#777',ls=':',lw=1)
                axes[0,col].text(clock+length/2,1.015,context,transform=axes[0,col].get_xaxis_transform(),ha='center',fontsize=8)
                clock+=length
            axes[2,col].set_xlabel('Controller round');axes[2,col].text(0,-.31,'\n'.join(notes),transform=axes[2,col].transAxes,fontsize=8,va='top')
            for ax in axes[:,col]:ax.set_xlim(.5,n+.5)
        for ax,label in zip(axes[:,0],['Actual R','PSNR (dB)','Accuracy (%)']):ax.set_ylabel(label)
        h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.956),ncol=2,frameon=False)
        fig.suptitle(f'V90.3 | {snr:g} dB | {profile} | {scenario}',fontsize=14,y=.995)
        footer='ANALYTIC ENGINEERING FIXTURE - NOT NEURAL RESULTS' if fixture else 'Fresh actual neural queries; paired channel streams across all initialization variants and both methods'
        fig.text(.5,.018,footer+' | GP/length/beta unchanged; initialization and safety-qualification costs are recorded separately',ha='center',fontsize=7.5)
        fig.subplots_adjust(top=.86,bottom=.15,left=.065,right=.985,wspace=.14,hspace=.20)
        for ext in ('png','svg','pdf'):fig.savefig(out/f'initialization_comparison_snr{snr:g}_{profile}_{scenario}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
