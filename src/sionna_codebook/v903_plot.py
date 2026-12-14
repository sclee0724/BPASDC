"""Actual measured reference + sequential BO figures. No fit/interpolation."""
from pathlib import Path
import collections,csv,zipfile
import numpy as np
from v76_io import read


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def diagnostics(root):
    root=Path(root);target=root/'v903_diagnostics.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==target or p.suffix in ('.pt','.pth','.npz','.zip','.pyc','.tmp') or p.name in ('.run.lock','partial.json'):continue
            z.write(p,p.relative_to(root))
    return target


def render(root):
    # Existing static R-search, reset/no-reset and GP snapshot figures remain.
    from v903_base_plot import render as original_figures
    root=Path(root);original_figures(root)
    from v903_compare_plot import render_comparison
    render_comparison(root)
    if not (root/'measured_reference_summary.csv').exists():return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    out=root/'figures';out.mkdir(exist_ok=True)
    reference=rows(root/'measured_reference_summary.csv')
    draws=rows(root/'reference_draw_means.csv')
    lookup={(r['context'],r['action']):r for r in reference}
    fixture=read(root/'settings.json')['execution']!='actual_neural_per_query'
    prefix='ANALYTIC ENGINEERING FIXTURE - NOT NEURAL DATA' if fixture else 'ACTUAL FROZEN TRANSCEIVER MEASUREMENTS'
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.grid':True,'grid.alpha':.14,'svg.fonttype':'path','pdf.fonttype':42})
    def save(fig,name):
        for ext in ('png','svg','pdf'):fig.savefig(out/(name+'.'+ext),dpi=165,bbox_inches='tight')
        plt.close(fig)
    noise_records=[]
    for path in sorted((root/'traces').glob('*/summary.json')):
        s=read(path)
        if s['status']!='completed' or s['replicate']!=0 or s['method']!='no_reset' or not s['scenario'].startswith('stationary'):continue
        rr=rows(path.with_name('rounds.csv'));snapshots=read(path.with_name('posterior_snapshots.json'))
        if not snapshots:continue
        mode=collections.Counter(r['action'].split('_')[1] for r in rr).most_common(1)[0][0]
        context=s['schedule'][0][1]
        ref=sorted([v for v in reference if v['context']==context and v['mode']==mode],key=lambda v:int(v['c']))
        if not ref:continue
        rates=np.array([float(v['r']) for v in ref]);n=int(ref[0]['unique_images']);d=int(ref[0]['fresh_channel_draws'])
        for targets,tag in [([1,5,10,20],'early'),([1,10,20,40],'progress')]:
            chosen=[]
            for t in targets:
                snap=min(snapshots,key=lambda z:abs(z['round']-t))
                if snap['round'] not in [z['round'] for z in chosen]:chosen.append(snap)
            fig,axes=plt.subplots(2,len(chosen),figsize=(3.9*len(chosen),6.3),squeeze=False,sharex=True,sharey='row')
            for col,z in enumerate(chosen):
                ix=[i for i,k in enumerate(z['keys']) if k.endswith('_'+mode)]
                candidate_rates=np.array([int(z['keys'][i].split('_')[0][1:])/96 for i in ix])
                safe=np.array([z['safe'][i] for i in ix],bool);expand=np.array([z['expanders'][i] for i in ix],bool)
                ir=int(z['incumbent'].split('_')[0][1:])/96 if z['incumbent'] else -1
                minimum=safe&(candidate_rates<=ir+1e-12)
                points=[v for v in rr[:z['round']] if v['action'].endswith('_'+mode)]
                for row,metric,column,scale,threshold in [(0,'psnr','psnr_db',1,s['thresholds'][0]),(1,'accuracy','accuracy',100,100*s['thresholds'][1])]:
                    ax=axes[row,col];means=np.array([float(v[metric])*scale for v in ref])
                    low=np.array([float(v[metric+'_mc_low'])*scale for v in ref]);high=np.array([float(v[metric+'_mc_high'])*scale for v in ref])
                    ax.fill_between(rates,low,high,color='#939393',alpha=.18,linewidth=0)
                    ax.plot(rates,means,color='#808080',lw=1.6,marker='.',ms=2.2)
                    ax.scatter([float(v['query_r']) for v in points],[scale*float(v[column]) for v in points],marker='x',s=21,color='#2c853e',lw=1.05,alpha=.75,zorder=5)
                    seed=rr[0]
                    if seed['action'].endswith('_'+mode):ax.scatter(float(seed['query_r']),scale*float(seed[column]),marker='^',s=40,color='#2c853e',zorder=6)
                    observed=[scale*float(v[column]) for v in rr if v['action'].endswith('_'+mode)]
                    ymin=min(low.min(),min(observed,default=means.min()),threshold);ymax=max(high.max(),max(observed,default=means.max()),threshold)
                    span=max(1.,ymax-ymin);ylow=ymin-.09*span;yhigh=ymax+.06*span
                    ax.set_ylim(ylow,yhigh);ax.axhline(threshold,color='#ce40d6',ls='--',lw=1.05)
                    for rate,ok,ex,mm in zip(candidate_rates,safe,expand,minimum):
                        if ok:ax.add_patch(plt.Rectangle((rate-.5/96,ylow+.014*(yhigh-ylow)),1/96,.032*(yhigh-ylow),color='#f39819' if mm else '#8053bf' if ex else '#51b5ae',lw=0))
                    ax.set_xlim(.055,.516);ax.set_title(f'After round {z["round"]}',fontsize=11)
                    if row==1:ax.set_xlabel('R = c / 96')
            axes[0,0].set_ylabel('PSNR (dB)');axes[1,0].set_ylabel('Accuracy (%)')
            handles=[Line2D([0],[0],color='#808080',marker='.',lw=1.5,label='Actual reference mean + MC interval'),Line2D([0],[0],color='#ce40d6',ls='--',label='QoS threshold'),Line2D([0],[0],color='#2c853e',marker='x',ls='',label='Actual online samples'),Patch(color='#f39819',label=r'$M_t$ candidates'),Patch(color='#8053bf',label=r'$G_t\setminus M_t$ expanders'),Patch(color='#51b5ae',label=r'Remaining $S_t$')]
            fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False,fontsize=9)
            fig.suptitle(f'V90.3 measured BO process | {s["initialization_variant"]} | {context} | {s["profile"]} | {mode} | run 0',y=.995,fontsize=13)
            fig.text(.5,.038,f'{prefix} | same {n} images, {d} reference draws | initial observations before t1: {s["warmup_observations"]} | no interpolation or fit',ha='center',fontsize=8)
            fig.text(.5,.016,'Gray uncertainty is approximate Monte Carlo error conditional on these images; bars retain the original joint GP/physical-certificate eligibility.',ha='center',fontsize=8)
            fig.subplots_adjust(top=.90,bottom=.205,left=.065,right=.985,wspace=.07,hspace=.29)
            save(fig,f'{s["initialization_variant"]}_BO_process_{context}_{s["profile"]}_{mode}_{tag}')
        # Diagnose accuracy jitter without smoothing the real controller trace.
        matched=[(v,lookup.get((v['context_for_audit_only'],v['action']))) for v in rr]
        matched=[(v,b) for v,b in matched if b is not None]
        if matched:
            fig,axes=plt.subplots(3,1,figsize=(10.8,7.1),gridspec_kw={'height_ratios':[1,1,.85]})
            tt=[int(v['round']) for v,b in matched];actual=np.array([100*float(v['accuracy']) for v,b in matched]);expected=np.array([100*float(b['accuracy']) for v,b in matched])
            axes[0].plot(tt,actual,color='#2c853e',lw=1,label='Actual online Acc')
            axes[0].plot(tt,expected,color='#808080',lw=1.4,label='Measured reference at executed R/mode')
            axes[0].set_ylabel('Accuracy (%)');axes[0].legend(frameon=False,fontsize=8)
            lo=np.array([100*(float(b['accuracy_draw_p05'])-float(b['accuracy'])) for v,b in matched]);hi=np.array([100*(float(b['accuracy_draw_p95'])-float(b['accuracy'])) for v,b in matched])
            axes[1].fill_between(tt,lo,hi,color='#808080',alpha=.18,label='Reference draw 5-95% range')
            axes[1].plot(tt,actual-expected,color='#2c853e',lw=.9);axes[1].axhline(0,color='#555',lw=.8)
            axes[1].set_ylabel('Actual - reference (pp)');axes[1].legend(frameon=False,fontsize=8)
            key=rr[-1]['action'];dd=sorted([v for v in draws if v['context']==context and v['action']==key],key=lambda v:int(v['draw']))
            vals=np.array([100*float(v['accuracy']) for v in dd]);xx=np.arange(1,len(vals)+1)
            axes[2].scatter(xx,vals,s=12,color='#777',alpha=.6,label='Individual reference draw')
            axes[2].plot(xx,np.cumsum(vals)/xx,color='#2878a5',lw=1.5,label='Mean of measured draws so far')
            axes[2].set_xlabel('Reference channel repetitions');axes[2].set_ylabel('Accuracy (%)');axes[2].legend(frameon=False,fontsize=8)
            fig.suptitle(f'Accuracy variability | {context} | {s["profile"]} | final action {key}',y=.99,fontsize=13)
            fig.text(.5,.015,prefix+' | upper panels preserve every original controller round; no moving average or cherry-picking',ha='center',fontsize=8)
            fig.subplots_adjust(top=.92,bottom=.09,left=.11,right=.98,hspace=.29)
            save(fig,f'{s["initialization_variant"]}_accuracy_variability_{context}_{s["profile"]}')
            for action in sorted({v['action'] for v,b in matched}):
                vv=[(v,b) for v,b in matched if v['action']==action];delta=np.array([100*(float(v['accuracy'])-float(b['accuracy'])) for v,b in vv])
                noise_records.append(dict(trace_id=s['trace_id'],initialization_variant=s['initialization_variant'],context=context,profile=s['profile'],action=action,rounds=len(vv),mean_acc_residual_pp=float(delta.mean()),sd_acc_residual_pp=float(delta.std(ddof=1)) if len(delta)>1 else None))
    from v80_common import csvout
    csvout(noise_records,root/'accuracy_variability.csv')
    # Full measured transceiver response; different modes remain distinct.
    for context in sorted({v['context'] for v in reference}):
        fig,axes=plt.subplots(2,1,figsize=(8.3,6.3),sharex=True)
        for mode,color in [('quality','#2878a5'),('balanced','#db7625'),('slim','#229776')]:
            aa=sorted([v for v in reference if v['context']==context and v['mode']==mode],key=lambda v:int(v['c']))
            if not aa:continue
            x=[float(v['r']) for v in aa]
            for ax,metric,scale in [(axes[0],'psnr',1),(axes[1],'accuracy',100)]:
                ax.plot(x,[scale*float(v[metric]) for v in aa],color=color,lw=1.3,marker='.',ms=2.5,label=mode)
                ax.fill_between(x,[scale*float(v[metric+'_mc_low']) for v in aa],[scale*float(v[metric+'_mc_high']) for v in aa],color=color,alpha=.12,linewidth=0)
        axes[0].set_ylabel('PSNR (dB)');axes[1].set_ylabel('Accuracy (%)');axes[1].set_xlabel('R = c / 96');axes[0].legend(frameon=False,ncol=3)
        fig.suptitle('Measured reference | '+context,y=.99)
        fig.text(.5,.018,prefix+' | every plotted R actually measured; no curve fitting; MC intervals conditional on fixed control images',ha='center',fontsize=7.5)
        fig.subplots_adjust(top=.92,bottom=.10,left=.12,right=.98,hspace=.18)
        save(fig,'measured_transceiver_'+context)
