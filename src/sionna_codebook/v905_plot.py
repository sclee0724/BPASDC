"""Keep V904 GP/R figures and add concise threshold/class/mechanism panels."""
from pathlib import Path
import collections,csv,json,zipfile
import numpy as np
from v76_io import read,write
from v80_common import csvout


def rows(p):
    if not Path(p).exists() or not Path(p).stat().st_size:return []
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def threshold_report(root):
    root=Path(root);records=[];binding=[]
    for path in sorted((root/'traces').glob('*/summary.json')):
        s=read(path);rr=rows(path.with_name('rounds.csv'));p,a,d=s['thresholds']
        base={k:s[k] for k in ('snr','profile','finisher','scenario','method','replicate')}
        base.update(psnr_threshold=p,accuracy_threshold=a,trace_id=path.parent.name,
            status=s['status'],rounds=len(rr),audit_status=s['recommendation_status'],
            recommended_r=s.get('recommended_r'),final_r=s.get('final_r'),
            completion_queries=s.get('completion_queries',0),violations=s.get('violations',0),
            initialization_feasible=s['guard']['passed'])
        records.append(base)
        for phase,(count,ctx) in enumerate(s['schedule']):
            start=sum(n for n,_ in s['schedule'][:phase]);part=rr[start:start+count]
            if not part:continue
            tail=part[-min(20,len(part)):]
            binding.append(dict(base,phase=phase,context=ctx,phase_rounds=len(part),
                tail_mean_r=float(np.mean([float(v['query_r']) for v in tail])),
                tail_psnr_margin=float(np.mean([float(v['psnr_db']) for v in tail])-p),
                tail_accuracy_margin_pp=100*float(np.mean([float(v['accuracy']) for v in tail])-a),
                psnr_raw_violations=sum(float(v['psnr_db'])<p for v in part),
                accuracy_raw_violations=sum(float(v['accuracy'])<a for v in part),
                latency_raw_violations=sum(float(v['latency_ms'])>d for v in part)))
    csvout(records,root/'threshold_trace_results.csv');csvout(binding,root/'constraint_margins.csv')
    return records,binding


def diagnostics(root):
    root=Path(root)
    settings=read(root/'settings.json') if (root/'settings.json').exists() else {}
    version = settings.get('version')
    target = root / {'91.3':'v913_controller_diagnostics.zip','91.2':'v912_controller_diagnostics.zip','91.1':'v911_diagnostics.zip','91.0':'v910_diagnostics.zip','90.9':'v909_diagnostics.zip','90.8':'v908_diagnostics.zip','90.7':'v907_diagnostics.zip',
                     '90.6':'v906_diagnostics.zip'}.get(version,'v905_diagnostics.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.suffix in ('.pt','.pth','.npz','.zip','.pyc','.tmp') or p.name in ('.run.lock','partial.json'):continue
            z.write(p,p.relative_to(root))
    return target


def render(root):
    root=Path(root)
    from v904_plot import render as original_render
    original_render(root)
    records,binding=threshold_report(root)
    if (root/'image_diagnostics/manifest.json').exists():
        from v905_diagnostics import summarize
        summarize(root)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.grid':True,'grid.alpha':.13,'pdf.fonttype':42})
    out=root/'figures';out.mkdir(exist_ok=True)
    fixture=read(root/'settings.json')['execution']!='actual_neural_per_query'
    prefix='ENGINEERING FIXTURE, NOT RESEARCH' if fixture else 'FROZEN NEURAL INFERENCE; NO RETRAINING'
    def save(fig,name):
        for ext in ('png','pdf','svg'):fig.savefig(out/(name+'.'+ext),dpi=165,bbox_inches='tight')
        plt.close(fig)
    # Main outcome uses all repetitions, failures remain in denominators.
    for scenario in sorted({r['scenario'] for r in records}):
        subset=[r for r in records if r['scenario']==scenario]
        profiles=sorted({r['profile'] for r in subset});snrs=sorted({r['snr'] for r in subset},reverse=True)
        finishers=sorted({r['finisher'] for r in subset})
        fig,axes=plt.subplots(2,len(snrs),figsize=(5*len(snrs),7),squeeze=False)
        for j,snr in enumerate(snrs):
            for fi,fin in enumerate(finishers):
                for method,col,marker in [('no_reset','#2878a5','o'),('reset','#db7625','s')]:
                    rates=[];passes=[];counts=[]
                    for profile in profiles:
                        aa=[r for r in subset if (r['snr'],r['profile'],r['method'],r['finisher'])==(snr,profile,method,fin)]
                        cert=[r for r in aa if r['audit_status'].startswith('certified')]
                        rates.append(np.mean([r['recommended_r'] for r in cert]) if cert else np.nan)
                        passes.append(len(cert)/len(aa) if aa else np.nan);counts.append(f'{len(cert)}/{len(aa)}')
                    xx=np.arange(len(profiles))+(fi-(len(finishers)-1)/2)*.13
                    label=f'{method.replace("_"," ")} / {fin}'
                    axes[0,j].plot(xx,rates,color=col,marker=marker,ls='-' if fin=='local24' else '--',lw=1.2,label=label)
                    axes[1,j].plot(xx,passes,color=col,marker=marker,ls='-' if fin=='local24' else '--',lw=1.2,label=label)
                    # Tables retain exact n/pass; no misleading selected-only rate claim.
            for ax in axes[:,j]:ax.set_xticks(range(len(profiles)),profiles,rotation=35,ha='right')
            axes[0,j].set_title(f'{snr:g} dB');axes[0,j].set_ylim(.05,.52);axes[1,j].set_ylim(-.04,1.04)
        axes[0,0].set_ylabel('Audited recommendation R\n(mean of passed runs only)')
        axes[1,0].set_ylabel('Independent audit pass fraction\n(all planned runs in denominator)')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,frameon=False,fontsize=9)
        fig.suptitle(f'Threshold comparison | {scenario}');fig.text(.5,.012,prefix,ha='center',fontsize=8)
        fig.subplots_adjust(top=.9,bottom=.23,hspace=.58,wspace=.24);save(fig,'V905_thresholds_'+scenario)
    diag=root/'image_diagnostics'
    summary=rows(diag/'summary.csv');classes=rows(diag/'class_accuracy.csv');paired=rows(diag/'paired_adjacent_deltas.csv')
    probes=rows(diag/'mechanism_ablations.csv');drift=rows(diag/'latent_prefix_drift.csv')
    for cohort in sorted({v['cohort'] for v in summary}):
        for mode in sorted({v['mode'] for v in summary}):
            contexts=sorted({v['context'] for v in summary})
            fig,axes=plt.subplots(2,len(contexts),figsize=(3.4*len(contexts),6),squeeze=False)
            for j,ctx in enumerate(contexts):
                aa=sorted([v for v in summary if (v['cohort'],v['mode'],v['context'])==(cohort,mode,ctx)],key=lambda v:int(v['c']))
                x=[float(v['r']) for v in aa];acc=np.array([100*float(v['accuracy']) for v in aa]);se=np.array([100*float(v['channel_mc_sem']) for v in aa])
                axes[0,j].errorbar(x,acc,yerr=1.96*se,marker='.',color='#2878a5',lw=1.2,capsize=2,label='Measured Acc + conditional MC')
                axes[0,j].axhline(100*float(aa[0]['clean_accuracy']),color='#777',ls='--',lw=1,label='Clean-image classifier')
                axes[1,j].plot(x,[100*float(v['unstable_image_fraction']) for v in aa],color='#db7625',marker='.',label='Images switching correct/incorrect')
                axes[1,j].plot(x,[100*float(v['mean_temporal_flip_rate']) for v in aa],color='#229776',marker='.',label='Correctness flip per consecutive draw')
                axes[0,j].set_title(ctx);axes[1,j].set_xlabel('R = c / 96')
            axes[0,0].set_ylabel('Accuracy (%)');axes[1,0].set_ylabel('Image variability (%)')
            axes[0,0].legend(fontsize=7,frameon=False);axes[1,0].legend(fontsize=7,frameon=False)
            fig.suptitle(f'Image / channel variability | {cohort} | {mode}')
            fig.text(.5,.013,prefix+' | repeated channels do not increase the number of unique images',ha='center',fontsize=8)
            fig.subplots_adjust(top=.88,bottom=.12,wspace=.26);save(fig,f'V905_image_channel_{cohort}_{mode}')
            # Class heatmap covers every class, sorted only by its numeric ID.
            for ctx in contexts:
                cc=[v for v in classes if (v['cohort'],v['mode'],v['context'])==(cohort,mode,ctx)]
                rates=sorted({int(v['c']) for v in cc});mat=np.full((100,len(rates)),np.nan);counts=np.zeros(100,dtype=int)
                for v in cc:mat[int(v['class_id']),rates.index(int(v['c']))]=100*float(v['accuracy']);counts[int(v['class_id'])]=int(v['unique_images'])
                fig,ax=plt.subplots(figsize=(9.5,7))
                im=ax.imshow(mat,aspect='auto',origin='lower',vmin=0,vmax=100,cmap='viridis')
                ax.set_xticks(range(len(rates)),[f'{c}/96' for c in rates],rotation=40,ha='right');ax.set_ylabel('CIFAR-100 fine class ID');ax.set_xlabel('Actually measured R')
                fig.colorbar(im,ax=ax,label='Accuracy (%)')
                ax.set_title(f'Class accuracy | {cohort} | {ctx} | {mode}')
                fig.text(.5,.012,f'{prefix} | unique images per class: {counts[counts>0].min()}..{counts.max()}; full counts/uncertainty in CSV',ha='center',fontsize=8)
                fig.subplots_adjust(bottom=.18);save(fig,f'V905_class_accuracy_{cohort}_{ctx}_{mode}')
    for cohort in sorted({v['cohort'] for v in probes}):
        for mode in sorted({v['mode'] for v in probes}):
            contexts=sorted({v['context'] for v in probes});fig,axes=plt.subplots(2,len(contexts),figsize=(3.5*len(contexts),6.3),squeeze=False)
            for j,ctx in enumerate(contexts):
                for variant,color in [('normal','#2878a5'),('noiseless','#229776'),('oracle_csi','#db7625'),('semantic_off','#8757b8')]:
                    aa=[v for v in probes if (v['cohort'],v['mode'],v['context'],v['variant'])==(cohort,mode,ctx,variant)]
                    cs=sorted({int(v['c']) for v in aa})
                    for ax,metric,scale in [(axes[0,j],'psnr',1),(axes[1,j],'accuracy',100)]:
                        means=[];se=[]
                        for c in cs:
                            vv=np.array([scale*float(v[metric]) for v in aa if int(v['c'])==c]);means.append(vv.mean());se.append(vv.std(ddof=1)/np.sqrt(len(vv)) if len(vv)>1 else 0)
                        ax.errorbar(np.array(cs)/96,means,yerr=1.96*np.array(se),color=color,marker='.',lw=1.1,capsize=2,label=variant)
                axes[0,j].set_title(ctx);axes[1,j].set_xlabel('R = c / 96')
            axes[0,0].set_ylabel('PSNR (dB)');axes[1,0].set_ylabel('Accuracy (%)');axes[0,0].legend(frameon=False,fontsize=7)
            fig.suptitle(f'Nonmonotone mechanism probes | {cohort} | {mode}')
            fig.text(.5,.012,prefix+' | POSTHOC ABLATIONS | same images/noise/h; oracle also changes decoder SNR',ha='center',fontsize=8)
            fig.subplots_adjust(top=.88,bottom=.13,wspace=.27);save(fig,f'V905_mechanisms_{cohort}_{mode}')
    for cohort in sorted({v['cohort'] for v in paired}):
        for mode in sorted({v['mode'] for v in paired}):
            contexts=sorted({v['context'] for v in paired});fig,axes=plt.subplots(3,len(contexts),figsize=(3.4*len(contexts),8),squeeze=False)
            for j,ctx in enumerate(contexts):
                for i,metric,scale in [(0,'psnr',1),(1,'accuracy',100)]:
                    aa=sorted([v for v in paired if (v['cohort'],v['mode'],v['context'],v['metric'])==(cohort,mode,ctx,metric)],key=lambda v:int(v['c_to']))
                    x=[int(v['c_to']) for v in aa];y=np.array([scale*float(v['delta']) for v in aa]);se=np.array([scale*float(v['conditional_mc_sem']) for v in aa])
                    axes[i,j].errorbar(x,y,yerr=1.96*se,color='#2878a5',marker='.',lw=1,capsize=2);axes[i,j].axhline(0,color='#555',ls='--',lw=.8)
                dd=[v for v in drift if (v['cohort'],v['mode'],v['context'])==(cohort,mode,ctx)]
                for field,col,label in [('raw_prefix_relative_mse','#8757b8','Raw encoder prefix drift'),('normalized_prefix_relative_mse','#db7625','Normalized prefix drift')]:
                    cs=sorted({int(v['c_to']) for v in dd})
                    axes[2,j].plot(cs,[np.mean([float(v[field]) for v in dd if int(v['c_to'])==c]) for c in cs],marker='.',color=col,label=label)
                axes[0,j].set_title(ctx);axes[2,j].set_xlabel('c, for adjacent contrast c-1 to c')
            axes[0,0].set_ylabel('Paired PSNR change (dB)');axes[1,0].set_ylabel('Paired Acc change (pp)');axes[2,0].set_ylabel('Prefix relative MSE');axes[2,0].legend(frameon=False,fontsize=7)
            fig.suptitle(f'Adjacent-R nonmonotonicity | {cohort} | {mode}')
            fig.text(.5,.012,prefix+' | paired MC intervals are exploratory and unadjusted; prefix drift does not establish a decoder cause',ha='center',fontsize=8)
            fig.subplots_adjust(top=.9,bottom=.10,wspace=.3,hspace=.2);save(fig,f'V905_adjacent_R_{cohort}_{mode}')
    if paired:
        neg=[v for v in paired if v['negative_beyond_conditional_MC']=='True']
        write(dict(exploratory_negative_adjacent_contrasts=neg,
            interpretation='Conditional Monte Carlo evidence on fixed images, not a multiple-comparison-adjusted population proof. Compare confirm vs tune, noiseless, oracle CSI, semantic-off, and latent prefix drift before assigning a mechanism.'),diag/'nonmonotone_flags.json')
    index={
        'V905_thresholds_*.png':'SNR/Acc thresholds, audit pass fraction and certified recommendation R',
        '*BO_process*.png':'Original joint SafeBO candidate/expander/safe sets with actual measured reference',
        '*GP*.png':'Preserved GP predictions and uncertainty (see all figures in directory)',
        'V905_image_channel_*.png':'Fixed image difficulty vs independent channel variation',
        'V905_class_accuracy_*.png':'Class-specific accuracy and actual R; class n in CSV',
        'V905_mechanisms_*.png':'Paired actual/noiseless/oracle-CSI/semantic-off mechanism probes',
        'image_diagnostics/latent_prefix_drift.csv':'Adjacent-R encoder prefix and normalization drift, decoder width changes',
        'constraint_margins.csv':'Raw constraint margins and violation counts per channel phase',
        'scope':'All added diagnostics are post-terminal and never fed to SafeBO or final selection.'}
    write(index,root/'FIGURE_GUIDE.json')
