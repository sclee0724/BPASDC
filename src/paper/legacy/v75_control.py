"""Measured GP tuning, image-clustered noise, irreducible discrepancy bounds.

This is an empirical finite-grid SafeOpt extension. Development calibration is
reported as offline work and never counted as online discovery or a theorem.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd
from correlated_gp import CorrelatedTrendGP,candidate_plan
import bpasdc_v6_engine as core
from v7_io import write_json
from v7_gp import combine_images,independent_certificate,ImageAwareEpisode
from v6_control import JointAction,JointBOConfig
from v73_control import JointWidthMeasurement,render_joint
from v74_model import executed_compute
from v74_gp import fit_prior,interpolation_weights,TrendEpisode


class ClusterGP(CorrelatedTrendGP):
    def posterior(self,observations):
        result=super().posterior(observations)
        self.last_aggregated=[dict(action=r['action'],measurement=dict(n=r['n'],mean=r['mean'].tolist(),sem=r['sem'].tolist())) for r in self.records]
        return result


def fit_development(actions,panels,seed_observations,checks,lengths,amplitudes,beta):
    """Choose GP hyperparameters using held-out rates on a disjoint development pool.

    Coverage computed here is in-development calibration, not independent evidence.
    Checks contain only offline development observations, never certification data.
    """
    prior=fit_prior(actions,panels);keys=prior['keys'];maps={key:i for i,key in enumerate(keys)}
    # The same calibration images are evaluated across widths as well as rates.
    # Preserve those prior-mean correlations, consistently with the clustered
    # online observation noise. Independent width blocks would discard them.
    counts={len(p['samples']) for p in panels.values()}
    if len(counts)!=1:raise ValueError('Prior panels must contain the same aligned image cohort')
    if any('image_ids' in p for p in panels.values()):
        ids=[p.get('image_ids') for p in panels.values()]
        if any(v!=ids[0] for v in ids) or ids[0] is None:raise ValueError('Cross-width prior image alignment changed')
    n=next(iter(counts));covariance=np.asarray(prior['mean_covariance'])
    for metric in range(2):
        influence=np.zeros((n,len(actions)))
        for i,action in enumerate(actions):
            panel=panels[action.mode];v=np.asarray(panel['samples'])[:,:,metric]@interpolation_weights(panel['cs'],action.c)
            influence[:,i]=(v-v.mean())/math.sqrt(n*(n-1))
        covariance[metric]=influence.T@influence
    prior['mean_covariance']=covariance.tolist()
    prior['covariance']='paired-image Gram covariance across both rates and decoder widths'
    rows=[];candidates=[]
    for length in lengths:
        for amplitude in amplitudes:
            p=copy.deepcopy(prior)
            p['residual_scale']=(np.asarray(p['residual_scale'])*amplitude).tolist()
            gp=ClusterGP(keys,[dict(c=a.c,mode=a.mode) for a in actions],p,length)
            mean,var,_=gp.posterior(seed_observations)
            scores=[]
            for check in checks:
                i=maps[check['action']];value=np.asarray(check['measurement']['mean']);sem=np.asarray(check['measurement']['sem'])
                total=np.maximum(var[i,:2]+sem[:2]**2,1e-10)
                scale=np.asarray(prior['residual_scale'])[i,:2]
                scores.extend((np.log(total/scale**2)+(mean[i,:2]-value[:2])**2/total).tolist())
            score=float(np.mean(scores));rows.append(dict(length_scale=length,amplitude=amplitude,development_nlpd=score))
            candidates.append((score,length,p,mean,var))
    _,length,p,mean,var=min(candidates,key=lambda x:x[0])
    floor=np.zeros_like(mean);reports=[]
    for mode in dict.fromkeys(a.mode for a in actions):
        selected=[c for c in checks if c['action'].endswith('_'+mode)]
        errors=[];rates=[]
        for check in sorted(selected,key=lambda row:maps[row['action']]):
            i=maps[check['action']];m=np.asarray(check['measurement']['mean']);s=np.asarray(check['measurement']['sem'])
            errors.append(np.abs(mean[i]-m)+1.645*s)
            rates.append(actions[i].c)
            reports.append(dict(action=check['action'],predicted=mean[i].tolist(),measured=m.tolist(),sem=s.tolist()))
        # Keep discrepancy local in rate: a badly predicted c8 must not assign
        # that entire error to c48. Interpolation is an empirical calibration
        # assumption, not a claim of a uniform error bound between checked rates.
        errors=np.asarray(errors)
        indices=[i for i,a in enumerate(actions) if a.mode==mode]
        for metric,minimum in enumerate((.03,.003,.02)):
            floor[indices,metric]=np.maximum(minimum,np.interp(
                [actions[i].c for i in indices],rates,errors[:,metric])/beta)
    return dict(prior=p,length_scale=length,discrepancy_floor=floor.tolist(),
        candidates=rows,heldout_rate_predictions=reports,
        calibration_is_independent_coverage_test=False,
        purpose='rate-local interpolated development discrepancy; not a uniform probabilistic guarantee')


class CalibratedEpisode(TrendEpisode):
    def __init__(self,config,context,evaluator,output_dir,cal,certificate_sigma,max_queries):
        context=dict(context,discrepancy_calibration_sha256=hashlib.sha256(json.dumps(cal,sort_keys=True).encode()).hexdigest(),
            prior_sha256=hashlib.sha256(json.dumps(cal['prior'],sort_keys=True).encode()).hexdigest(),
            decision_policy='calibrated target/expander maximum safety width',
            declared_seed_candidates=[f'c48_{m}' for m in dict.fromkeys(a.mode for a in config.actions)])
        ImageAwareEpisode.__init__(self,config,context,evaluator,output_dir,cal['population_floor'],max_queries)
        self.plateau_evidence=None
        self.gp=ClusterGP(config.keys,[dict(c=a.c,mode=a.mode) for a in config.actions],cal['prior'],cal['length_scale'],config.observation_sem_floor)
        self.discrepancy=np.asarray(cal['discrepancy_floor'])
        self.cert_images=cal['certificate_images'];self.cert_sigma=certificate_sigma

    def posterior_snapshot(self):
        snap=super().posterior_snapshot()
        mean=np.asarray(snap['mean']);variance=np.asarray(snap['gp_variance'])
        # Include finite certificate sampling uncertainty already during online safety
        # decisions. This prevents selecting only against the easier pool-mean boundary.
        sampling=np.broadcast_to(self.population_floor,mean.shape).copy()
        sampling[:,1]=np.maximum(sampling[:,1],self.cert_sigma/self.config.confidence_sigma*
            np.sqrt(np.clip(mean[:,1]*(1-mean[:,1]),1e-6,.25)/self.cert_images))
        fixed=sampling**2+self.discrepancy**2
        total=variance+fixed
        lower,upper=self._bounds(mean,total)
        safe=self._safe(lower,upper)
        rates=np.array([a.c/96 for a in self.config.actions])
        lc=rates+self.config.latency_cost_weight*lower[:,2]
        uc=rates+self.config.latency_cost_weight*upper[:,2]
        minimizers=safe & (lc<=uc[safe].min()+1e-12) if safe.any() else safe.copy()
        # Optimistic updates affect only learnable GP variance; fixed discrepancy and
        # future finite-cohort sampling uncertainty stay in every fantasy bound.
        _,_,cov=self.gp.posterior(self.state['observations'])
        expanders=np.zeros(len(safe),bool);possible=np.zeros(len(safe),int)
        for index in np.flatnonzero(safe):
            fm=mean.copy();fv=variance.copy()
            delta=self.config.confidence_sigma*np.sqrt(variance[index])*np.array([1.,1.,-1.])
            for metric in range(3):
                den=variance[index,metric]+max(self.config.observation_sem_floor[metric],sampling[index,metric])**2
                cross=cov[metric,:,index]
                fm[:,metric]+=cross/den*delta[metric]
                fv[:,metric]-=cross**2/den
            fl,fu=self._bounds(fm,np.maximum(fv,0)+fixed)
            possible[index]=int((self._safe(fl,fu)&~safe).sum());expanders[index]=possible[index]>0
        margin_scale=np.array([.5,.02,.3])
        lo_margin=np.min(np.stack([lower[:,0]-self.config.thresholds[0],lower[:,1]-self.config.thresholds[1],
            self.config.thresholds[2]-upper[:,2]],axis=1)/margin_scale,axis=1)
        hi_margin=np.min(np.stack([upper[:,0]-self.config.thresholds[0],upper[:,1]-self.config.thresholds[1],
            self.config.thresholds[2]-lower[:,2]],axis=1)/margin_scale,axis=1)
        snap.update(variance=total.tolist(),lower=lower.tolist(),upper=upper.tolist(),safe=safe.tolist(),
            expanders=expanders.tolist(),possible_expansions=possible.tolist(),potential_minimizers=minimizers.tolist(),
            cost_lower=lc.tolist(),cost_upper=uc.tolist(),normalized_width=(hi_margin-lo_margin).tolist(),
            fixed_variance=fixed.tolist(),algorithm='calibrated clustered-noise empirical SafeOpt; target/expander acquisition')
        return snap

    def decide(self):
        snap=self.posterior_snapshot();safe=np.asarray(snap['safe'])
        if not safe.any():return None,'no_calibrated_safe_action',snap
        if self.state['recovery_required']:
            i=self.config.keys.index(self.state['seed_action'])
            return (i,'recover_at_verified_seed',snap) if safe[i] else (None,'recovery_seed_not_calibrated_safe',snap)
        counts=np.array([sum(r['action']==k for r in self.state['rows']) for k in self.config.keys])
        candidates=safe & (np.asarray(snap['expanders'])|np.asarray(snap['potential_minimizers'])) & (counts<self.max_queries)
        indices=np.flatnonzero(candidates)
        if not len(indices):return None,'safe_frontier_exhausted_or_repeat_budget',snap
        i=max(indices,key=lambda j:(snap['normalized_width'][j]/math.sqrt(1+counts[j]),snap['possible_expansions'][j],-snap['cost_lower'][j]))
        return int(i),('calibrated_safe_expander' if snap['expanders'][i] else 'calibrated_safe_minimizer'),snap

    def summary(self):
        result=super().summary()
        result.update(repeat_budget_policy='hard per-action query budget; exhaustion is an explicit stop',
            gp_model='image-clustered noise, development-selected kernel, fixed discrepancy and certificate-sampling bounds',
            acquisition='maximum normalized safety interval width over safe potential minimizers and expanders',
            certificate_sigma=self.cert_sigma,certificate_images=self.cert_images,
            development_calibration_is_not_an_independent_coverage_test=True)
        return result


def partitions(data,seed,calibration_images):
    # All pools are disjoint within this invocation. Earlier versions have exposed
    # these validation data; this is explicitly a reused research validation setup.
    rng=np.random.default_rng(seed+707)
    fit=rng.permutation(len(data['gp_fit'])).tolist();cal=rng.permutation(len(data['gp_cal'])).tolist()
    split=min(250,len(fit)//2);n=min(calibration_images,max(2,len(cal)//2))
    return dict(prior=fit[:split],certification=fit[split:],calibration=cal[:n],online=cal[n:],
        all_development_pools_reused_across_research_versions=True,new_independent_generalization_claim=False)


def calibration(model,classifier,data,cfg,args,snr,parts,folder,actions,fingerprint):
    spec=dict(fingerprint=fingerprint,snr=snr,parts=parts,repeats=args.bo_calibration_repeats,
        lengths=args.bo_length_scales,amplitudes=args.bo_amplitudes,beta=args.bo_beta)
    path=folder/'calibration.json';progress=folder/'calibration_progress.json'
    if path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved['spec']!=spec:raise ValueError('BO calibration recipe mismatch')
        return saved
    raw={}
    if progress.exists():
        saved=json.loads(progress.read_text(encoding='utf-8'))
        if saved['spec']!=spec:raise ValueError('Calibration resume mismatch')
        raw=saved['raw']
    modes=list(dict.fromkeys(a.mode for a in actions))
    anchor_cs=[6,12,16,24,32,40,48];check_cs=[8,20,28,36,44]
    if cfg.profile=='debug':anchor_cs=[6,24,48];check_cs=[12,32]
    for label,ds,indices,cs in [('prior',data['gp_fit'],parts['prior'],anchor_cs),
                               ('calibration',data['gp_cal'],parts['calibration'],check_cs)]:
        measure=JointWidthMeasurement(model,classifier,ds,indices,cfg,args,snr,'joint_width',label+'_development',panel_size=len(indices))
        for mode in modes:
            for c in cs:
                key=f'{label}:c{c}_{mode}';entries=raw.setdefault(key,[])
                for repeat in range(len(entries),args.bo_calibration_repeats):
                    if core.STOP_REQUESTED:raise KeyboardInterrupt('Offline calibration saved')
                    entries.append(measure(f'c{c}_{mode}',cfg.seed+80000+c*100+repeat))
                    write_json(dict(spec=spec,raw=raw),progress)
                print('V75_CALIBRATION',key,combine_images(entries)['mean'],flush=True)
    panels={};seed_observations=[];checks=[]
    for mode in modes:
        values=[];times=[];se=[];reference_ids=None
        for c in anchor_cs:
            entries=raw[f'prior:c{c}_{mode}'];record=combine_images(entries);by_image={}
            for entry in entries:
                v=entry['image_statistics']
                for i,p,a in zip(v['ids'],v['psnr'],v['accuracy']):by_image.setdefault(i,[]).append([p,a])
            ids=sorted(by_image)
            if reference_ids is not None and ids!=reference_ids:raise ValueError('Prior anchor image alignment changed')
            reference_ids=ids
            values.append(np.array([np.mean(by_image[k],axis=0) for k in ids]))
            times.append(record['mean'][2]);se.append(record['sem'][2])
            if c==48:seed_observations.extend(dict(action=f'c{c}_{mode}',measurement=e) for e in entries)
        panels[mode]=dict(cs=anchor_cs,samples=np.stack(values,axis=1).tolist(),latency=times,latency_sem=se,image_ids=reference_ids)
        for c in check_cs:checks.append(dict(action=f'c{c}_{mode}',measurement=combine_images(raw[f'calibration:c{c}_{mode}'])))
    fitted=fit_development(actions,panels,seed_observations,checks,
        [float(v) for v in args.bo_length_scales.split(',')],[float(v) for v in args.bo_amplitudes.split(',')],args.bo_beta)
    fitted.update(spec=spec,population_floor=[.05,.4/math.sqrt(len(parts['online'])),.02],
        certificate_images=len(parts['certification']),offline_measurements=sum(len(v) for v in raw.values()),
        online_history_prefill=0,canonical_test_used=False,thresholds_changed=False)
    write_json(fitted,path);pd.DataFrame(fitted['candidates']).to_csv(folder/'gp_candidates.csv',index=False)
    return fitted


def certify(proposal,measure,thresholds,sigma,repeats,folder,seed,modes):
    plan=candidate_plan(proposal,modes) if proposal else []
    path=folder/'reused_cohort_validation.json'
    spec=dict(plan=plan,thresholds=list(thresholds),sigma=sigma,repeats=repeats,seed=seed,cohort=measure.cohort)
    if path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved['spec']!=spec:raise ValueError('Certification recipe mismatch')
        return saved
    progress=folder/'certification_progress.json';checks=[]
    if progress.exists():
        saved=json.loads(progress.read_text(encoding='utf-8'))
        if saved['spec']!=spec:raise ValueError('Certification resume mismatch')
        checks=saved['checks']
    chosen=next((c['action'] for c in checks if c['certificate']['passed']),None)
    write_json(dict(spec=spec,checks=checks),progress) # Freeze plan before reading any new outcomes.
    for index in range(len(checks),len(plan)):
        if chosen:break
        if core.STOP_REQUESTED:raise KeyboardInterrupt('Certification progress saved')
        action=plan[index]
        measured=combine_images([measure(action,seed+index*1000+j) for j in range(repeats)])
        check=independent_certificate(measured,thresholds,sigma)
        check['claim']='Empirical certificate on reused research validation cohort; no new independent generalization evidence'
        checks.append(dict(action=action,measurement=measured,certificate=check))
        write_json(dict(spec=spec,checks=checks),progress)
        if check['passed']:chosen=action
    out=dict(spec=spec,checks=checks,recommended_action=chosen,first_proposal_pass=bool(checks and checks[0]['certificate']['passed']),
        cohort_reused_from_earlier_versions=True,new_independent_generalization_claim=False)
    write_json(out,path);return out


def controller_studies(model,classifier,data,cfg,args,fingerprint):
    parts=partitions(data,cfg.seed,args.bo_calibration_images)
    write_json(parts,Path(cfg.root)/'controller_partitions.json')
    modes=args.bo_modes.split(',');snrs=[15.] if cfg.profile=='debug' else [float(v) for v in args.bo_snrs.split(',')]
    studies=['fixed','diagnostic'] if args.bo_study=='both' else [args.bo_study]
    sigma=max(args.bo_beta,NormalDist().inv_cdf(1-.05/(len(snrs)*len(studies)*args.controller_runs*5*3)))
    costs={m:executed_compute(model,48,m)['decoder_macs'] for m in modes}
    actions=tuple(JointAction(c,m,costs[m]/max(costs.values())) for c in core.CS for m in modes)
    root=Path(cfg.root)/'safe_bo'/(args.bo_tag+'_'+core.model_digest(model)[:10]);summaries=[]
    for snr in snrs:
        folder=root/f'{cfg.train_channel}_snr{snr:g}';folder.mkdir(parents=True,exist_ok=True)
        cal=calibration(model,classifier,data,cfg,args,snr,parts,folder,actions,fingerprint)
        online=JointWidthMeasurement(model,classifier,data['gp_cal'],parts['online'],cfg,args,snr,'joint_width','online_validation')
        validation=JointWidthMeasurement(model,classifier,data['gp_fit'],parts['certification'],cfg,args,snr,'joint_width','reused_certification',panel_size=len(parts['certification']))
        for study in studies:
            thresholds=(args.bo_psnr,args.bo_accuracy if study=='fixed' else args.diagnostic_accuracy,args.bo_delay_ms)
            for run in range(args.controller_runs):
                target=folder/study/f'run_{run:03d}'
                config=JointBOConfig(actions=actions,thresholds=thresholds,seed_actions=('c48_quality',),
                    seed_repeats=args.bo_seed_repeats,confidence_sigma=args.bo_beta,seed_confidence_sigma=args.bo_beta,
                    length_scale=(cal['length_scale'],.35),output_scale=tuple(np.median(cal['prior']['residual_scale'],axis=0)),
                    latency_scope=args.bo_latency_scope,latency_cost_weight=args.bo_latency_cost_weight,seed=cfg.seed+100*run,
                    threshold_provenance=dict(frozen_before_episode=True,study=study),
                    prior_provenance=dict(source='offline development calibration, explicitly costed',canonical_test_used=False))
                episode=CalibratedEpisode(config,online.context(),online,target,cal,sigma,args.max_queries_per_action)
                if episode.state['status']=='needs_seed':episode.certify_seed(online,lambda:core.STOP_REQUESTED)
                result=episode.run(args.controller_rounds,validation_evaluator=online,stop_callback=lambda:core.STOP_REQUESTED,
                    round_callback=lambda row:print('V75_BO_ROUND',json.dumps(row),flush=True))
                if core.STOP_REQUESTED:raise KeyboardInterrupt('BO checkpoint saved')
                proposal=episode.recommend_action()
                checked=certify(proposal,validation,thresholds,sigma,args.certification_repeats,target,cfg.seed+91000+run*100,modes)
                result.update(study=study,snr_db=snr,run=run,gp_recommended_action=proposal,
                    recommended_action=checked['recommended_action'],certification=checked,
                    offline_measurements=cal['offline_measurements'],gp_hyperparameters_selected_before_episode=True,
                    new_independent_generalization_claim=False)
                write_json(result,target/'summary.json');summaries.append(result)
                render_joint(episode,target,animate=not args.no_animation)
                pd.json_normalize(summaries).to_csv(root/'study_summary.csv',index=False)
                print('V75_SAFE_BO',json.dumps(result),flush=True)
    return summaries
