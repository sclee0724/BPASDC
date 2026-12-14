"""Actual-image calibration, neighbor diagnostics, joint rate/budget BO."""
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd
import bpasdc_v6_engine as core
from v7_control import controller_partitions
from v7_io import write_json
from v7_gp import combine_images
from v6_control import JointAction,JointBOConfig
from v73_control import JointWidthMeasurement,certify,render_joint
from v74_model import executed_compute
from v74_gp import fit_prior,TrendEpisode


def calibration(model,classifier,data,cfg,args,snr,parts,folder,fingerprint,actions):
    path=folder/'calibration.json';progress=folder/'calibration_progress.json'
    cs=sorted({int(x) for x in args.calibration_cs.split(',')})
    if cs[0]!=6 or cs[-1]!=48 or len(cs)<3:raise ValueError('At least three anchors, including c6/c48, required')
    spec=dict(fingerprint=fingerprint,snr=snr,cs=cs,parts=parts,
        repeats=args.bo_calibration_repeats,keys=[a.key for a in actions],
        latency_scope=args.bo_latency_scope,latency_repeats=args.latency_repeats,
        latency_warmups=args.latency_warmups,symbol_rate=args.symbol_rate,
        implementation='V74 paired anchor covariance and width-specific rate residuals')
    if path.exists():
        r=json.loads(path.read_text(encoding='utf-8'))
        if r['spec']!=spec:raise ValueError('BO calibration recipe changed; use a new BO tag')
        return r
    raw={}
    if progress.exists():
        saved=json.loads(progress.read_text(encoding='utf-8'))
        if saved['spec']!=spec:raise ValueError('Calibration resume mismatch')
        raw=saved['raw']
    modes=list(dict.fromkeys(a.mode for a in actions))
    measure=JointWidthMeasurement(model,classifier,data['gp_fit'],parts['prior'],cfg,args,
        snr,'joint_width','prior_validation',panel_size=len(parts['prior']))
    for mode in modes:
        for c in cs:
            key=f'c{c}_{mode}';entries=raw.setdefault(key,[])
            for j in range(len(entries),args.bo_calibration_repeats):
                if core.STOP_REQUESTED:raise KeyboardInterrupt('Calibration progress saved')
                entries.append(measure(key,cfg.seed+70000+c*100+j))
                write_json(dict(spec=spec,raw=raw),progress)
            print('V74_ANCHOR',key,'snr',snr,combine_images(entries)['mean'],flush=True)
    panels={};image_rows=[];records={}
    for mode in modes:
        by_rate=[];lat=[];se=[];ids_reference=None
        for c in cs:
            key=f'c{c}_{mode}';records[key]=combine_images(raw[key])
            combined={}
            for entry in raw[key]:
                v=entry['image_statistics']
                for image,p,a in zip(v['ids'],v['psnr'],v['accuracy']):
                    combined.setdefault(image,[]).append((p,a))
            ids=sorted(combined)
            if ids_reference is not None and ids!=ids_reference:raise ValueError('Anchor image pairing changed')
            ids_reference=ids
            values=np.array([np.mean(combined[i],axis=0) for i in ids])
            by_rate.append(values);lat.append(records[key]['mean'][2]);se.append(records[key]['sem'][2])
            image_rows.extend(dict(image_id=i,mode=mode,c=c,psnr_db=float(v[0]),accuracy=float(v[1]))
                              for i,v in zip(ids,values))
        panels[mode]=dict(cs=cs,samples=np.stack(by_rate,axis=1).tolist(),latency=lat,latency_sem=se)
    prior=fit_prior(actions,panels)
    errors=np.array([r['sem'] for r in records.values()])
    floor=[max(.03,float(np.median(errors[:,0]))*math.sqrt(len(parts['prior'])/len(parts['online']))),
           max(.005,.4/math.sqrt(len(parts['online']))),.02]
    report=dict(spec=spec,prior=prior,records=records,population_floor=floor,
        initial_seed_screening='c48 of each advertised budget; potentially infeasible validation, not online safe deployment',
        thresholds_changed=False,online_prefill_count=0,fitted_on_test=False)
    write_json(report,path);pd.DataFrame(image_rows).to_csv(folder/'anchor_images.csv',index=False)
    return report


def controller_studies(model,classifier,data,cfg,args,fingerprint):
    parts=controller_partitions(data,cfg.seed)
    write_json(parts,Path(cfg.root)/'controller_partitions.json')
    modes=args.bo_modes.split(',');snrs=[15.] if cfg.profile=='debug' else [float(s) for s in args.bo_snrs.split(',')]
    studies=['fixed','diagnostic'] if args.bo_study=='both' else [args.bo_study]
    sigma=max(args.bo_beta,NormalDist().inv_cdf(1-.05/(len(snrs)*len(studies)*args.controller_runs*5*3)))
    costs={m:executed_compute(model,48,m)['decoder_macs'] for m in modes}
    actions=tuple(JointAction(c,m,costs[m]/max(costs.values())) for c in core.CS for m in modes)
    # Budget adapters can add MACs. Coordinates describe measured executed work,
    # not an assumed monotonic relationship between width and wall-clock delay.
    root=Path(cfg.root)/'safe_bo'/(args.bo_tag+'_'+core.model_digest(model)[:10]);summaries=[]
    for snr in snrs:
        folder=root/f'{cfg.train_channel}_snr{snr:g}';folder.mkdir(parents=True,exist_ok=True)
        cal=calibration(model,classifier,data,cfg,args,snr,parts,folder,fingerprint,actions)
        online=JointWidthMeasurement(model,classifier,data['gp_cal'],parts['online'],cfg,args,
            snr,'joint_width','online_validation')
        independent=JointWidthMeasurement(model,classifier,data['gp_fit'],parts['certification'],cfg,args,
            snr,'joint_width','independent_controller_certification',panel_size=len(parts['certification']))
        typical=np.median(np.asarray(cal['prior']['residual_scale']),axis=0)
        for study in studies:
            thresholds=(args.bo_psnr,args.bo_accuracy if study=='fixed' else args.diagnostic_accuracy,args.bo_delay_ms)
            for run in range(args.controller_runs):
                target=folder/study/f'run_{run:03d}'
                config=JointBOConfig(actions=actions,thresholds=thresholds,seed_actions=('c48_quality',),
                    seed_repeats=args.bo_seed_repeats,confidence_sigma=args.bo_beta,seed_confidence_sigma=args.bo_beta,
                    length_scale=(args.bo_length_scale,.35),output_scale=tuple(typical),
                    prior_mean=tuple(np.median(cal['prior']['mean'],axis=0)),
                    latency_scope=args.bo_latency_scope,latency_cost_weight=args.bo_latency_cost_weight,
                    seed=cfg.seed+run*100,max_violations=1,
                    threshold_provenance=dict(study=study,frozen_before_episode=True,canonical_test_used=False),
                    prior_provenance=dict(source='paired sparse gp_fit anchor cohort',fitted_on_test=False))
                episode=TrendEpisode(config,online.context(),online,target,cal['prior'],cal['population_floor'],args.max_queries_per_action)
                if episode.state['status']=='needs_seed':episode.certify_seed(online,lambda:core.STOP_REQUESTED)
                if episode.state['status']=='running' and not episode.state['rows']:
                    snap=episode.posterior_snapshot()
                    connectivity=dict(safe_count=sum(snap['safe']),seed_certificates=episode.state.get('budget_seed_certificates',{}),
                        unmeasured_safe_actions=[key for i,key in enumerate(snap['keys']) if snap['safe'][i] and
                            key not in {r['action'] for r in episode.state['observations']}],neighbors={})
                    for m in modes:
                        i=snap['keys'].index(f'c47_{m}')
                        connectivity['neighbors'][m]=dict(action=f'c47_{m}',safe=snap['safe'][i],
                            lower=snap['lower'][i],upper=snap['upper'][i])
                    write_json(connectivity,target/'connectivity.json')
                    print('V74_CONNECTIVITY',json.dumps(connectivity),flush=True)
                summary=episode.run(args.controller_rounds,validation_evaluator=online,
                    stop_callback=lambda:core.STOP_REQUESTED,
                    round_callback=lambda row:print('V74_BO_ROUND',json.dumps(row),flush=True))
                if core.STOP_REQUESTED:raise KeyboardInterrupt('BO state saved')
                proposal=episode.recommend_action();checked=None
                if proposal is not None:
                    checked=certify(proposal,episode.state['seed_action'],independent,thresholds,sigma,
                        args.certification_repeats,target,cfg.seed+92000+run*100,allowed_modes=tuple(modes))
                chosen=checked['deployment_recommended_action'] if checked else None
                summary.update(gp_recommended_action=proposal,recommended_action=chosen,independent_certification=checked,
                    snr_db=snr,run=run,study=study,thresholds=list(thresholds),directory=str(target),
                    canonical_test_used_for_selection=False,global_optimum_claim=False)
                write_json(summary,target/'summary.json');summaries.append(summary)
                render_joint(episode,target,animate=not args.no_animation)
                pd.json_normalize(summaries).to_csv(root/'study_summary.csv',index=False)
                print('V74_SAFE_BO',json.dumps(summary),flush=True)
    return summaries
