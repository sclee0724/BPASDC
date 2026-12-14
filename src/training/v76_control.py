"""Current-experiment disjoint pools, real neural measurements, calibrated BO."""
import math
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Subset
from v76_io import bootstrap_legacy, read, write, fingerprint
bootstrap_legacy()
import bpasdc_v6_engine as core
from v73_validation import stable_evaluation
from v74_gp import fit_prior, interpolation_weights
from correlated_gp import aggregate_observations
from v76_episode import Episode
from v76_gp import empirical_certificate


def make_splits(data, seed):
    """Keep all original training/held-out memberships; repartition held-out data.

    In the 50k CIFAR training set this allocates: tuning750, confirmation750,
    prior250, bias calibration250, online750, certification2250. The current
    phases are disjoint. Some images were seen in earlier research versions.
    """
    rng = np.random.default_rng(seed+760)
    val = rng.permutation(len(data['val'])).tolist()
    fit = rng.permutation(len(data['gp_fit'])).tolist()
    cal = rng.permutation(len(data['gp_cal'])).tolist()
    nv = max(2, int(.3*len(val)))
    nf, nc = max(2, int(.2*len(fit))), max(2, int(.2*len(cal)))
    end_online = len(cal)-max(2,int(.2*len(cal)))
    result = dict(tune=val[:nv],confirm=val[nv:2*nv],prior=fit[:nf],
        bias=cal[:nc],online=cal[nc:end_online],
        certificate=dict(val=val[2*nv:],gp_fit=fit[nf:],gp_cal=cal[end_online:]),
        original_training_membership_unchanged=True,canonical_test_used=False,
        current_phase_memberships_disjoint=True,new_independent_generalization_claim=False)
    groups = [set('val:'+str(i) for i in result['tune']),
        set('val:'+str(i) for i in result['confirm']),
        set('gp_fit:'+str(i) for i in result['prior']),
        set('gp_cal:'+str(i) for i in result['bias']),
        set('gp_cal:'+str(i) for i in result['online']),
        {k+':'+str(i) for k,v in result['certificate'].items() for i in v}]
    if any(len(g)<2 for g in groups) or any(a&b for i,a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError('Not enough disjoint held-out images')
    return result


class Measurement:
    def __init__(self,model,classifier,ds,ids,cfg,args,snr,split,repeats=2):
        if 'test' in split.lower() or len(ids)!=len(ds) or len(set(ids))!=len(ids):
            raise ValueError('Distinct, named non-test measurement images required')
        self.model,self.classifier,self.cfg,self.args = model,classifier,cfg,args
        self.ids,self.repeats = list(ids),repeats
        self.context = dict(channel=cfg.train_channel,snr_db=float(snr),split=split,
            real_images=cfg.profile=='research',
            source_cohort=fingerprint(ids),latency_scope=args.bo_latency_scope,
            model_digest=core.model_digest(model),classifier=core.evaluator_signature(classifier),
            semantic_refinement_enabled=model.semantic_enabled,
            pool_images=len(ids),panel_images=len(ids),fixed_full_online_panel=True)
        self.batches = [(x.to(core.DEVICE),y.to(core.DEVICE)) for x,y in core.loader(ds,cfg,batch=cfg.batch)]

    @torch.inference_mode()
    def __call__(self,action,seed):
        if self.model.semantic_enabled!=self.context['semantic_refinement_enabled']:
            raise ValueError('Frozen model functional flag changed')
        ctext,mode = action.split('_',1)
        c = int(ctext[1:])
        if c not in range(6,49) or mode not in ('slim','balanced','quality'):
            raise ValueError('Action outside the slimmable domain')
        outcomes = []
        with self.model.budget(mode):
            for repeat in range(self.repeats):
                psnr,correct = [],[]
                for batch,(x,y) in enumerate(self.batches):
                    image = core.v5_inference(self.model,x,c,self.context['snr_db'],
                        self.cfg.train_channel,self.cfg,seed+repeat*1000003+batch*1009)
                    psnr.extend(core.psnr_each(x,image).cpu().tolist())
                    with torch.autocast(core.DEVICE.type,enabled=False):
                        correct.extend((self.classifier(image.float()).argmax(1)==y).float().cpu().tolist())
                outcomes.append(np.c_[psnr,correct])
            timing = core.v5_latency_measurement(self.model,self.batches[0][0],c,self.context['snr_db'],
                self.cfg.train_channel,self.cfg,self.args,seed+789)
        scores = np.mean(outcomes,axis=0)
        avg = scores.mean(0)
        se = scores.std(0,ddof=1)/math.sqrt(len(scores))
        se[1] = max(se[1],.5/len(scores))
        latency = timing['processing_ms'] if self.args.bo_latency_scope=='transceiver_processing' else timing['end_to_end_ms']
        return dict(mean=[float(avg[0]),float(avg[1]),latency],
            sem=[float(se[0]),float(se[1]),timing['processing_sem_ms']],n=len(scores),
            image_statistics=dict(ids=self.ids,psnr=scores[:,0].tolist(),accuracy=scores[:,1].tolist()),
            provenance=dict(**self.context,action=action,channel_seed=int(seed),channel_draws=self.repeats,
                unique_images=len(scores),repeated_images_are_independent=False,timing=timing,
                receiver_inputs='received physical payload, rate, receiver estimated SNR',
                payload_ratio=c/96,transmitted_ratio=core.transmitted_ratio(self.model,c)))


def measure_subset(model,classifier,data,key,indices,cfg,args,snr,label,repeats):
    return Measurement(model,classifier,Subset(data[key],indices),[key+':'+str(i) for i in indices],
        cfg,args,snr,label,repeats)


def calibration(model,classifier,data,cfg,args,parts,snr,folder,actions,run_hash):
    folder.mkdir(parents=True,exist_ok=True)
    spec = dict(run_hash=run_hash,model=core.model_digest(model),parts=parts,snr=snr,
        semantic_refinement_enabled=model.semantic_enabled,
        length_scale=args.length_scale,repeats=args.calibration_repeats,beta=args.bo_beta)
    final,partial = folder/'calibration.json',folder/'calibration_progress.json'
    if final.exists():
        saved = read(final)
        if saved['spec']!=spec:
            raise ValueError('Calibration settings changed')
        return saved
    raw = {}
    if partial.exists():
        saved = read(partial)
        if saved['spec']!=spec:
            raise ValueError('Partial calibration settings changed')
        raw = saved['raw']
    anchors = [6,12,24,36,48] if cfg.profile!='debug' else [6,24,48]
    checks = [8,16,28,40] if cfg.profile!='debug' else [12,32]
    for label,key,indices,rates in [('prior','gp_fit',parts['prior'],anchors),
                                  ('bias','gp_cal',parts['bias'],checks)]:
        measure = measure_subset(model,classifier,data,key,indices,cfg,args,snr,
            label+'_development',args.calibration_repeats)
        for mode in ('slim','balanced','quality'):
            for c in rates:
                action = f'c{c}_{mode}'
                name = label+':'+action
                if name not in raw:
                    if core.STOP_REQUESTED:
                        raise KeyboardInterrupt('Calibration progress saved')
                    raw[name] = measure(action,cfg.seed+760000+c*31)
                    write(dict(spec=spec,raw=raw),partial)
                print('V76_CALIBRATION',name,raw[name]['mean'],flush=True)
    panels = {}
    for mode in ('slim','balanced','quality'):
        rows = [raw[f'prior:c{c}_{mode}'] for c in anchors]
        ids = rows[0]['image_statistics']['ids']
        if any(r['image_statistics']['ids']!=ids for r in rows):
            raise ValueError('Prior anchor pairing changed')
        samples = [np.c_[r['image_statistics']['psnr'],r['image_statistics']['accuracy']] for r in rows]
        panels[mode] = dict(cs=anchors,samples=np.stack(samples,axis=1).tolist(),
            latency=[r['mean'][2] for r in rows],latency_sem=[r['sem'][2] for r in rows],image_ids=ids)
    objects = [SimpleNamespace(**arm,key=f"c{arm['c']}_{arm['mode']}") for arm in actions]
    prior = fit_prior(objects,panels)
    mean = np.asarray(prior['mean'])
    covariance = np.asarray(prior['mean_covariance'])
    discrepancy = np.zeros_like(mean)
    offsets = np.zeros_like(mean)
    reports = []
    # Full cross-width covariance of shared-image prior means.
    n = len(parts['prior'])
    for m in range(2):
        influence = np.empty((n,len(actions)))
        for i,arm in enumerate(actions):
            values = np.asarray(panels[arm['mode']]['samples'])[:,:,m] @ interpolation_weights(anchors,arm['c'])
            influence[:,i] = (values-values.mean())/math.sqrt(n*(n-1))
        covariance[m] = influence.T @ influence
    bias_influence = [np.zeros((len(parts['bias']),len(actions))) for _ in range(2)]
    for mode in ('slim','balanced','quality'):
        idx = [i for i,a in enumerate(actions) if a['mode']==mode]
        values = [raw[f'bias:c{c}_{mode}'] for c in checks]
        errors = []
        for c,row in zip(checks,values):
            i = next(i for i in idx if actions[i]['c']==c)
            difference = np.asarray(row['mean'])-mean[i]
            # Pessimistic correction: never raise accuracy/PSNR from one small
            # calibration cohort, and never lower latency to create feasibility.
            correction = np.r_[np.minimum(difference[:2],0),max(difference[2],0)]
            errors.append((np.abs(difference)+1.645*np.asarray(row['sem']))/args.bo_beta)
            reports.append(dict(action=f'c{c}_{mode}',prior_mean=mean[i].tolist(),
                actual_mean=row['mean'],correction=correction.tolist(),
                unique_images=row['n'],development_only=True))
        corrections = np.array([r['correction'] for r in reports if r['action'].endswith('_'+mode)])
        for m in range(3):
            offsets[idx,m] = np.interp([actions[i]['c'] for i in idx],checks,corrections[:,m])
            discrepancy[idx,m] = np.maximum((.03,.003,.02)[m],np.interp(
                [actions[i]['c'] for i in idx],checks,np.asarray(errors)[:,m]))
        for i in idx:
            weights = interpolation_weights([6]+checks+[48],actions[i]['c'])[1:-1]
            # End extrapolation uses the nearest checked rate for uncertainty too.
            if actions[i]['c']<=checks[0]:
                weights = np.eye(len(checks))[0]
            elif actions[i]['c']>=checks[-1]:
                weights = np.eye(len(checks))[-1]
            else:
                weights = interpolation_weights(checks,actions[i]['c'])
            for m,name in enumerate(('psnr','accuracy')):
                scores = np.stack([r['image_statistics'][name] for r in values],axis=1) @ weights
                bias_influence[m][:,i] = (scores-scores.mean())/math.sqrt(len(scores)*(len(scores)-1))
    # The correction's finite-image uncertainty remains in the prior. It is not
    # erased because calibration residuals happen to fit their own data.
    for m in range(2):
        covariance[m] += bias_influence[m].T @ bias_influence[m]
    prior.update(mean=(mean+offsets).tolist(),mean_covariance=covariance.tolist())
    result = dict(spec=spec,prior=prior,discrepancy_std=discrepancy.tolist(),
        length_scale=args.length_scale,population_floor=[.05,.4/math.sqrt(len(parts['online'])),.02],
        bias_checks=reports,offset=offsets.tolist(),offline_measurements=len(raw),
        calibration_is_a_development_fit=True,independent_coverage_claim=False,
        canonical_test_used=False,thresholds_changed=False)
    write(result,final)
    return result


def certify(proposal,measure,config,folder,seed):
    path = folder/'certification.json'
    plan = [] if proposal is None else list(dict.fromkeys([
        proposal,f"c{min(48,int(proposal.split('_')[0][1:])+8)}_quality",'c48_quality']))
    spec = dict(proposal=proposal,plan=plan,thresholds=config['thresholds'],
        sigma=config['certificate_sigma'],context=measure.context,seed=seed)
    checks = []
    if path.exists():
        result = read(path)
        if result['spec']!=spec:
            raise ValueError('Certification settings changed')
        checks = result['checks']
        if result['complete']:
            return result
    chosen = next((r['action'] for r in checks if r['certificate']['passed']),None)
    for i in range(len(checks),len(plan)):
        if chosen is not None:
            break
        if core.STOP_REQUESTED:
            raise KeyboardInterrupt('Certification progress saved')
        action = plan[i]
        measured = measure(action,seed+10000*i)
        certificate = empirical_certificate(measured,config['thresholds'],config['certificate_sigma'])
        checks.append(dict(action=action,measurement=measured,certificate=certificate))
        if certificate['passed']:
            chosen = action
        write(dict(spec=spec,checks=checks,recommended_action=chosen,complete=False),path)
    result = dict(spec=spec,checks=checks,recommended_action=chosen,complete=True,
        first_proposal_passed=bool(checks and checks[0]['certificate']['passed']),
        backoff_used=chosen is not None and chosen!=proposal,
        current_training_selection_and_online_pools_disjoint=True,
        previously_exposed_research_images=True,new_independent_generalization_claim=False)
    write(result,path)
    return result


def render(episode):
    import matplotlib.pyplot as plt
    rows = episode.state['rows']
    snapshots = episode.state['snapshots']+[episode.snap()]
    root = episode.folder
    fig,axes = plt.subplots(3,1,figsize=(10,8))
    if rows:
        axes[0].step([0]+[r['round'] for r in rows],
            [rows[0]['safe_count_before']]+[r['safe_count_after'] for r in rows],where='post')
        for mode in ('slim','balanced','quality'):
            points = [r for r in rows if r['mode']==mode]
            axes[1].scatter([r['round'] for r in points],[r['c']/96 for r in points],s=16,label=mode)
        axes[1].legend()
        axes[2].plot([r['round'] for r in rows],[r['accuracy']*100 for r in rows],'.-',label='actual full-panel mean')
        bad = [r for r in rows if r['raw_batch_violation']]
        axes[2].scatter([r['round'] for r in bad],[r['accuracy']*100 for r in bad],marker='x',color='r',label='raw QoS miss (any metric)')
    axes[2].axhline(100*episode.config['thresholds'][1],color='r',ls='--')
    for ax,label in zip(axes,('GP / measured-seed safe settings','Actual queried payload c/96','Accuracy (%)')):
        ax.set_ylabel(label)
        ax.set_xlabel('Actual new query round')
        ax.grid(alpha=.2)
    scope = 'measured neural model' if episode.context.get('real_images') else 'SYNTHETIC FUNCTIONAL CHECK ONLY'
    fig.suptitle('V76 BO | '+scope+' | '+episode.state['status']+' | target='+episode.config['safety_target'])
    fig.tight_layout()
    fig.savefig(root/'progress.png',dpi=150)
    plt.close(fig)
    wanted = {0,5,10,25,50,100,len(rows)}
    for snap in snapshots:
        if snap['round'] not in wanted:
            continue
        for mode in ('quality','slim','balanced'):
            ix = [i for i,a in enumerate(episode.config['actions']) if a['mode']==mode]
            x = np.array([episode.config['actions'][i]['c']/96 for i in ix])
            means,lo,hi = [np.asarray(snap[k])[ix] for k in ('mean','lower','upper')]
            safe = np.array(snap['safe'])[ix]
            expander = np.array(snap['expanders'])[ix]
            fig,axes = plt.subplots(4,1,figsize=(9,11),sharex=True)
            cost = x+episode.config['latency_weight']*means[:,2]
            axes[0].plot(x,cost,color='C0')
            axes[0].fill_between(x,x+episode.config['latency_weight']*lo[:,2],
                x+episode.config['latency_weight']*hi[:,2],alpha=.2)
            axes[0].set_ylabel('Objective: rate + latency cost')
            used = [r for r in rows if r['round']<=snap['round'] and r['mode']==mode]
            axes[0].scatter([r['c']/96 for r in used],
                [r['c']/96+episode.config['latency_weight']*r['latency_ms'] for r in used],
                c='k',marker='x',s=25)
            for m,ax in enumerate(axes[1:]):
                multiplier = 100 if m==1 else 1
                ax.plot(x,means[:,m]*multiplier,label='GP mean')
                ax.fill_between(x,lo[:,m]*multiplier,hi[:,m]*multiplier,alpha=.2,label='declared GP bounds')
                ax.axhline(episode.config['thresholds'][m]*multiplier,color='r',ls='--')
                field = ('psnr_db','accuracy','latency_ms')[m]
                ax.scatter([r['c']/96 for r in used],[r[field]*multiplier for r in used],
                    c='k',marker='x',s=25,label='actual online measurement')
                ax.set_ylabel(('PSNR (dB)','Accuracy (%)','Processing / E2E (ms)')[m])
            for ax in axes:
                ax.fill_between(x,.95,1.,where=safe,step='mid',transform=ax.get_xaxis_transform(),color='green',alpha=.35)
                ax.scatter(x[expander],np.full(expander.sum(),.92),transform=ax.get_xaxis_transform(),
                    marker='|',color='orange',s=60)
                ax.grid(alpha=.2)
            axes[1].legend(fontsize=8,loc='lower right')
            axes[-1].set_xlabel('Payload rate c/96')
            fig.suptitle(f'V76 {mode} / round {snap["round"]} / {episode.config["safety_target"]} QoS\n'
                +scope+' | green: safe | orange: expanders | no assumed truth curve')
            fig.tight_layout()
            fig.savefig(root/f'posterior_{mode}_round_{snap["round"]:03d}.png',dpi=130)
            plt.close(fig)


def control(model,classifier,data,cfg,args,parts,run_hash):
    root = Path(cfg.root)/'safe_bo'
    root.mkdir(parents=True,exist_ok=True)
    actions = [dict(c=c,mode=m) for m in ('slim','balanced','quality') for c in range(6,49)]
    studies = ['diagnostic','fixed'] if args.bo_study=='both' else [args.bo_study]
    snrs = [float(s) for s in args.bo_snrs.split(',')]
    sigma = max(args.bo_beta,NormalDist().inv_cdf(1-.05/(len(studies)*len(snrs)*args.controller_runs*3*3)))
    cert_ds = ConcatDataset([Subset(data[k],v) for k,v in parts['certificate'].items()])
    cert_ids = [k+':'+str(i) for k,v in parts['certificate'].items() for i in v]
    summaries = []
    digest,classifier_digest = core.model_digest(model),core.model_digest(classifier)
    semantic_flag = model.semantic_enabled
    for snr in snrs:
        folder = root/f'awgn_snr{snr:g}'
        cal = calibration(model,classifier,data,cfg,args,parts,snr,folder,actions,run_hash)
        online = measure_subset(model,classifier,data,'gp_cal',parts['online'],cfg,args,snr,
            'online_full_panel',args.online_repeats)
        certificate = Measurement(model,classifier,cert_ds,cert_ids,cfg,args,snr,
            'reserved_development_certification',args.certification_repeats)
        for study in studies:
            for run in range(args.controller_runs):
                target = folder/study/f'run_{run:03d}'
                config = dict(actions=actions,thresholds=[args.bo_psnr,
                    args.diagnostic_accuracy if study=='diagnostic' else args.bo_accuracy,args.bo_delay_ms],
                    beta=args.bo_beta,sem_floor=[.03,.003,.015],safety_target=args.safety_target,
                    panel_n=len(parts['online']),seed_repeats=args.seed_repeats,
                    max_queries=args.max_queries_per_action,rounds=args.controller_rounds,
                    latency_weight=args.latency_weight,certificate_images=len(cert_ids),
                    certificate_sigma=sigma,recommend_probability=args.recommend_probability,
                    seed=cfg.seed+76000+run*101+int(snr*10))
                episode = Episode(config,cal,online.context,target)
                result = episode.run(online,stop=lambda:core.STOP_REQUESTED,
                    callback=lambda row: print('V76_BO_ROUND',__import__('json').dumps(row),flush=True))
                cert = certify(result['gp_proposal'],certificate,config,target,
                    cfg.seed+761000+100*run)
                result.update(snr_db=snr,study=study,run=run,certification=cert,
                    recommended_action=cert['recommended_action'],current_certification_images=len(cert_ids),
                    offline_measurements=cal['offline_measurements'],new_independent_generalization_claim=False)
                write(result,target/'summary.json')
                render(episode)
                summaries.append(result)
                write(summaries,root/'study_summary.json')
                print('V76_BO_SUMMARY',__import__('json').dumps({k:result[k] for k in
                    ('snr_db','study','run','status','rounds','initial_safe_count','final_safe_count',
                     'raw_batch_violation_count','statistically_confirmed_mean_violation_count','recommended_action')}),flush=True)
    if core.model_digest(model)!=digest or core.model_digest(classifier)!=classifier_digest or model.semantic_enabled!=semantic_flag:
        raise RuntimeError('BO modified frozen transceiver/evaluator')
    return summaries
