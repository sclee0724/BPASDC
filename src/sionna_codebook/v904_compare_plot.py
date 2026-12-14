"""Keep control trajectories, terminal queries, and audited recommendations distinct."""
from pathlib import Path
import collections,csv
import numpy as np
from v76_io import read
from v80_common import csvout

LABELS={'legacy':'Original endpoint','aligned0':'Aligned; zero extra queries','local12':'Aligned; local budget12','local24':'Aligned; local budget24'}
COLORS={'no_reset':'#2878a5','reset':'#db7625'}
def rows(p):
    if not p.exists() or not p.stat().st_size:return []
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def render_comparison(root):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    groups=collections.defaultdict(list);records=[]
    for p in sorted((root/'traces').glob('*/summary.json')):
        s=read(p);rr=rows(p.with_name('rounds.csv'));cq=rows(p.with_name('completion_queries.csv'))
        groups[(s['snr'],s['profile'],s['scenario'])].append((s,rr,cq,p))
        records.append(dict(trace_id=s['trace_id'],finisher=s['finisher'],method=s['method'],snr=s['snr'],
            profile=s['profile'],scenario=s['scenario'],replicate=s['replicate'],
            last_control_R=float(rr[-1]['query_r']) if rr else None,
            legacy_proposal_R=(s.get('legacy_end_proposal') or {}).get('r'),
            selected_terminal_R=s.get('proposal',{}).get('r'),certified_recommendation_R=s.get('recommended_r'),
            recommendation_status=s['recommendation_status'],completion_queries=len(cq),
            completion_violations=sum(str(v['raw_violation']).lower()=='true' for v in cq),
            audit_beta=s.get('audit_beta'),audit_retried=False))
    csvout(records,root/'terminal_decisions.csv')
    fixture=read(root/'settings.json')['execution']!='actual_neural_per_query'
    prefix='ANALYTIC FIXTURE - NOT NEURAL RESULTS' if fixture else 'Fresh frozen-neural observations'
    for (snr,profile,scenario),data in sorted(groups.items()):
        variants=[v for v in LABELS if any(s['finisher']==v for s,rr,cq,p in data)]
        fig,axes=plt.subplots(2,2,figsize=(12,7.1),sharex=True)
        for col,method in enumerate(['no_reset','reset']):
            for j,name in enumerate(variants):
                selected=[(s,rr,cq) for s,rr,cq,p in data if s['finisher']==name and s['method']==method]
                for i,(s,rr,cq) in enumerate(selected):
                    x=j+(i-(len(selected)-1)/2)*.09
                    if rr:axes[0,col].scatter(x-.025,float(rr[-1]['query_r']),color='#444',s=25,marker='o',zorder=3)
                    proposed=s.get('proposal',{}).get('r');certified=s.get('recommended_r')
                    if proposed is not None:axes[0,col].scatter(x,proposed,color='#3c78a0',s=25,marker='s',alpha=.75,zorder=4)
                    if certified is not None:axes[0,col].scatter(x+.025,certified,color='#269273',s=38,marker='^',zorder=5)
                success=sum(s['recommendation_status']=='certified_lower_r' for s,rr,cq in selected)
                q=np.mean([len(cq) for s,rr,cq in selected]) if selected else 0
                bad=sum(sum(str(v['raw_violation']).lower()=='true' for v in cq) for s,rr,cq in selected)
                not_started=sum(not rr for s,rr,cq in selected)
                axes[0,col].text(j,.065,f'lower-R audit {success}/{len(selected)}'+(f'\nnot started {not_started}' if not_started else ''),ha='center',fontsize=8)
                axes[1,col].bar(j,q,color=COLORS[method],width=.5,alpha=.8)
                axes[1,col].text(j,q+.3,f'{q:.1f} queries\n{bad} violations',ha='center',va='bottom',fontsize=8)
            axes[0,col].set_ylim(.04,.54);axes[0,col].set_ylabel('R = c / 96')
            axes[0,col].set_title('No reset' if method=='no_reset' else 'Reset')
            axes[1,col].set_ylabel('Extra terminal queries (mean)');axes[1,col].set_ylim(0,30)
            axes[1,col].set_xticks(range(len(variants)),[v.replace('aligned','align') for v in variants])
            for ax in axes[:,col]:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        handles=[Line2D([0],[0],marker=m,ls='',color=c,label=l) for m,c,l in [('o','#444','Last actual control R'),('s','#3c78a0','Candidate frozen before audit'),('^','#269273','Independent audit passed')]]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False,fontsize=9)
        fig.suptitle(f'V90.4 endpoint comparison | {snr:g} dB | {profile} | {scenario}',y=.995,fontsize=14)
        fig.text(.5,.018,prefix+' | individual repetitions; failed audits remain in denominators; final recommendations are not extra control rounds',ha='center',fontsize=8)
        fig.subplots_adjust(top=.85,bottom=.09,left=.075,right=.985,wspace=.22,hspace=.18)
        for ext in ['png','svg','pdf']:fig.savefig(out/f'endpoint_comparison_snr{snr:g}_{profile}_{scenario}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    prediction_plots(root,groups,prefix)


def prediction_plots(root,groups,prefix):
    import matplotlib.pyplot as plt
    reference={(v['context'],v['action']):v for v in rows(root/'measured_reference_summary.csv')}
    diagnostics=[]
    for (snr,profile,scenario),data in sorted(groups.items()):
        chosen=[(s,rr,p) for s,rr,cq,p in data if s['finisher']=='legacy' and s['replicate']==0 and rr]
        if not chosen:continue
        fig,axes=plt.subplots(2,2,figsize=(12,6.9),sharex=True,sharey='row')
        for col,method in enumerate(['no_reset','reset']):
            item=next(((s,rr,p) for s,rr,p in chosen if s['method']==method),None)
            if item is None:continue
            s,rr,p=item;t=np.arange(1,len(rr)+1)
            for row,metric,scale,threshold in [(0,'psnr',1,s['thresholds'][0]),(1,'accuracy',100,100*s['thresholds'][1])]:
                actual=np.array([float(v['psnr_db' if row==0 else 'accuracy'])*scale for v in rr])
                mu=np.array([float(v['query_gp_'+metric+'_mean'])*scale for v in rr])
                lo=np.array([float(v['query_gp_'+metric+'_lower'])*scale for v in rr])
                hi=np.array([float(v['query_gp_'+metric+'_upper'])*scale for v in rr])
                ax=axes[row,col];ax.fill_between(t,lo,hi,color='#2878a5',alpha=.15)
                ax.plot(t,mu,color='#2878a5',lw=1.2,label='GP mean before query')
                ax.plot(t,actual,color='#444',lw=.8,label='Actual fresh observation')
                matched=[(i,reference.get((v['context_for_audit_only'],v['action']))) for i,v in enumerate(rr)]
                matched=[(i,r) for i,r in matched if r]
                if matched:ax.plot([i+1 for i,r in matched],[float(r[metric])*scale for i,r in matched],color='#269273',ls='--',lw=1,label='Posthoc matched reference')
                ax.axhline(threshold,color='#bd4045',ls=':',lw=1)
                for v in rr:
                    if str(v['channel_change_declared_after_action']).lower()=='true':ax.axvline(int(v['round'])-.5,color='#777',ls=':',lw=1)
                ax.grid(alpha=.13)
                if row==0:ax.set_title('No reset' if method=='no_reset' else 'Reset')
                else:ax.set_xlabel('Original control round')
            axes[0,col].set_ylabel('PSNR (dB)');axes[1,col].set_ylabel('Accuracy (%)')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False,fontsize=9)
        fig.suptitle(f'GP prediction vs observation | {snr:g} dB | {profile} | {scenario} | run0',y=.995,fontsize=13)
        fig.text(.5,.018,prefix+' | same unchanged control prefix for all endpoint variants; predictions are saved BEFORE each observation',ha='center',fontsize=8)
        fig.subplots_adjust(top=.85,bottom=.14,left=.075,right=.985,wspace=.16,hspace=.16)
        for ext in ['png','svg','pdf']:fig.savefig(root/'figures'/f'GP_prediction_snr{snr:g}_{profile}_{scenario}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
        for s,rr,cq,p in data:
            for v in rr:
                ref=reference.get((v['context_for_audit_only'],v['action']))
                if ref is None:continue
                diagnostics.append(dict(trace_id=s['trace_id'],finisher=s['finisher'],method=s['method'],round=v['round'],context=v['context_for_audit_only'],
                    action=v['action'],GP_psnr_mean=v['query_gp_psnr_mean'],observed_psnr=v['psnr_db'],reference_psnr=ref['psnr'],
                    GP_lower_above_reference_MC_upper=float(v['query_gp_psnr_lower'])>float(ref['psnr_mc_high']),
                    GP_accuracy_mean=v['query_gp_accuracy_mean'],observed_accuracy=v['accuracy'],reference_accuracy=ref['accuracy']))
    csvout(diagnostics,root/'GP_prediction_diagnostics.csv')
