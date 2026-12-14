"""Continue the measured V74 supernet; select trials without touching canonical test."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
import bpasdc_v6_engine as core
from v7_io import write_json
from v7_pipeline import load_source
from v73_validation import partitions,stable_evaluation
from v73_pipeline import evaluate
from v74_model import ProtectedSlimmableJSCC,protected_digest,executed_compute
from v74_training import observations,point_comparison
from v75_training import TRIALS,train_trial,optimizer_for,update,rank_candidate
from v75_control import controller_studies


def preflight(model,classifier,data,cfg,args):
    source=core.cpu_state(model);rng=core.rng_state();original=core.model_digest(model);ev=core.model_digest(classifier)
    x,y=next(iter(core.epoch_loader(core.training_plain_data(data),cfg,0,0)))
    reports={}
    for scope,recipe in [('quality',dict(TRIALS['semantic'])),('width',dict(lr=args.width_lr,encoder_factor=0.,log_mix=0.,task_ratio=args.width_task_ratio))]:
        model.load_state_dict(source);protected=protected_digest(model)
        teacher=copy.deepcopy(model).eval() if scope=='width' else None
        if teacher is not None:
            for p in teacher.parameters():p.requires_grad_(False)
        opt,trainable=optimizer_for(model,recipe,scope);ema=core.EMA(model,args.ema_decay)
        reports[scope]=dict(update(model,teacher,classifier,ema,opt,x,y,cfg,args,recipe,scope,0),trainable=trainable)
        if scope=='width' and (protected_digest(model)!=protected or protected_digest(ema.model)!=protected):raise RuntimeError('Width protection failed')
        if scope=='quality' and protected_digest(model)==protected:raise RuntimeError('Joint quality step did not update shared backbone')
        del opt,ema,teacher
    model.load_state_dict(source);model.eval();core.restore_rng(rng)
    if core.model_digest(model)!=original or core.model_digest(classifier)!=ev:raise RuntimeError('Preflight mutated source/evaluator')
    profiles=[executed_compute(model,48,m) for m in ('slim','balanced','quality')]
    if len({tuple(p['widths']) for p in profiles})!=3:raise RuntimeError('All deployed decoders must actually differ in width')
    probe=Path(cfg.root)/'checkpoint_write_probe.pt';core.atomic_save(dict(tensor=torch.ones(1)),probe)
    if not torch.equal(core.safe_load(probe)['tensor'],torch.ones(1)):raise RuntimeError('Checkpoint read/write failure')
    result=dict(passed=True,joint_shared_update_verified=True,narrow_update_protects_maximum=True,
        source_restored=True,classifier_unchanged=True,profiles=profiles,training_steps=reports)
    write_json(result,Path(cfg.root)/'preflight.json');return result


def training(model,classifier,data,cfg,args,source,split,fingerprint):
    folder=Path(cfg.root)/'transceiver';folder.mkdir(exist_ok=True)
    baseline_path=folder/'source_tuning.csv'
    baseline=observations(model,classifier,data,cfg,split['tune'],args.validation_repeats)
    baseline.to_csv(baseline_path,index=False)
    quality_baseline=baseline[baseline.decoder_mode=='quality']
    horizon=args.pilot_epochs+args.continue_epochs
    names=args.trials.split(',');reports=[]
    shortlist=folder/'pilot_selection.json'
    if shortlist.exists():
        picked=json.loads(shortlist.read_text(encoding='utf-8'))
        if picked['fingerprint']!=fingerprint:raise ValueError('Pilot selection fingerprint mismatch')
    else:
        for name in names:
            model.load_state_dict(source);core.seed_all(args.seed+200)
            report=train_trial(model,classifier,data,cfg,args,folder/'trials'/name,TRIALS[name],
                'quality',quality_baseline,split['tune'],fingerprint,args.pilot_epochs,horizon)
            reports.append(dict(name=name,**report))
        ranked=sorted(reports,key=lambda r:r['best']['score'],reverse=True)
        picked=dict(fingerprint=fingerprint,promoted=[r['name'] for r in ranked[:min(args.promote,len(ranked))]],
            trials=reports,no_source_improvement_gate=True,selection_data='neural tune only; canonical test excluded')
        write_json(picked,shortlist)
    if args.phase=='pilot':return dict(pilot_only=True,promoted=picked['promoted'],trials=len(picked['trials']))
    continued=[]
    for name in picked['promoted']:
        model.load_state_dict(source);core.seed_all(args.seed+200)
        report=train_trial(model,classifier,data,cfg,args,folder/'trials'/name,TRIALS[name],
            'quality',quality_baseline,split['tune'],fingerprint,horizon,horizon)
        continued.append(dict(name=name,**report))
    eligible=[r for r in continued if r['best']['practical_gain']]
    winner=max(eligible,key=lambda r:r['best']['score']) if eligible else None
    model.load_state_dict(core.safe_load(folder/'trials'/winner['name']/'best.pt')['model'] if winner else source)
    quality_state=core.cpu_state(model)
    write_json(dict(continued=continued,chosen_trial=winner['name'] if winner else None,
        source_retained=winner is None,source_fallback_happens_after_continuation=True),folder/'quality_selection.json')
    # Adapters were trained around an older backbone. Retrain narrow budgets around
    # the newly selected shared representation while exactly protecting quality.
    before=observations(model,classifier,data,cfg,split['tune'],args.validation_repeats)
    before.to_csv(folder/'before_width.csv',index=False)
    recipe=dict(lr=args.width_lr,encoder_factor=0.,log_mix=0.,task_ratio=args.width_task_ratio)
    protected=protected_digest(model)
    widths=train_trial(model,classifier,data,cfg,args,folder/'width',recipe,'width',before,split['tune'],
        fingerprint,args.width_epochs,args.width_epochs)
    width_accepted=bool(widths['best']['regression_guard_passed'] and widths['best']['practical_gain'])
    if not width_accepted:model.load_state_dict(quality_state)
    if protected_digest(model)!=protected:raise RuntimeError('Width training changed maximum path')
    candidate=core.cpu_state(model);digest=core.model_digest(model)
    candidate_tune=observations(model,classifier,data,cfg,split['tune'],args.validation_repeats)
    # One tuning-selected candidate receives confirmation. This cohort was exposed
    # in earlier versions, so it is reused research validation, not fresh evidence.
    confirmation=observations(model,classifier,data,cfg,split['confirm'],args.validation_repeats)
    model.load_state_dict(source)
    original=observations(model,classifier,data,cfg,split['confirm'],args.validation_repeats)
    model.load_state_dict(candidate)
    confirmation.to_csv(folder/'confirmation_candidate.csv',index=False)
    original.to_csv(folder/'confirmation_source.csv',index=False)
    points=point_comparison(original,confirmation,cfg);points.to_csv(folder/'confirmation_points.csv',index=False)
    quality_evidence=rank_candidate(original,confirmation,cfg,'quality')
    width_evidence=rank_candidate(original,confirmation,cfg,'width')
    selected=dict(fingerprint=fingerprint,selected_model_digest=digest,chosen_trial=winner['name'] if winner else None,
        quality_improved=quality_evidence['practical_gain'],slimmable_improved=width_evidence['practical_gain'],
        quality_confirmation=quality_evidence,width_confirmation=width_evidence,
        width_stage_selected=width_accepted,width_stage=widths,
        source_retained=core.model_digest(model)==hash_model_state(source),
        neural_confirmation_cohort_reused=True,new_independent_generalization_claim=False,
        research_candidate_not_deployment_approved=True,canonical_test_used_for_selection=False)
    core.atomic_save(dict(model=candidate,digest=digest,fingerprint=fingerprint),folder/'selected.pt')
    write_json(selected,folder/'selection.json');candidate_tune.to_csv(folder/'selected_tuning.csv',index=False)
    print('V75_SELECTION',json.dumps(selected),flush=True)
    return selected


def hash_model_state(state):
    # Use the same verified digest implementation rather than a second hash format.
    h=hashlib.sha256()
    for name,tensor in state.items():
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run(args,device):
    environment=core.verify_torch_device(args,device)
    name=args.run_name or f'v75_{args.profile}_h200_gpu{args.gpu}_seed{args.seed}'
    root=args.project_root.expanduser().resolve()/'runs'/name
    for source_path in (args.source_run,args.base_run):
        if source_path:
            source_path=source_path.expanduser().resolve()
            if root==source_path or root.is_relative_to(source_path) or source_path.is_relative_to(root):raise ValueError('Outputs must be separate from source runs')
    root.mkdir(parents=True,exist_ok=True)
    cfg,weights,classifier,imported=load_source(args,root)
    source_split_seed=cfg.seed
    cfg.seed=args.seed
    if cfg.train_channel!='awgn':raise ValueError('This continuation experiment requires the compatible AWGN V74 model')
    cfg.batch,cfg.effective_batch,cfg.workers=args.micro_batch,args.effective_batch,args.workers
    cfg.cache_transceiver_gpu=args.cache_transceiver_gpu and core.DEVICE.type=='cuda'
    cfg.decoder_policy='slimmable';cfg.decoder_mode='quality'
    if args.data:cfg.cifar100_path=str(args.data.expanduser())
    if args.cache_root:cfg.cifar_cache_root=str(args.cache_root.expanduser())
    refine_width,refine_depth,adapter_rank=96,4,128
    if cfg.profile=='debug':
        cfg.decoder_width=64;cfg.batch=args.micro_batch=2;cfg.effective_batch=args.effective_batch=4;cfg.workers=0
        args.workers=0;args.pilot_epochs=args.continue_epochs=args.width_epochs=args.validation_every=1
        args.validation_images=4;args.validation_repeats=1;args.trials='mse_low,semantic';args.promote=1
        args.controller_runs,args.controller_rounds,args.controller_batch=1,4,8
        args.latency_warmups,args.latency_repeats,args.bo_calibration_repeats=0,2,1
        args.test_images,args.test_repeats,args.no_animation=16,1,True
        args.bo_length_scales,args.bo_amplitudes='.12,.22','1'
        refine_width,refine_depth,adapter_rank=24,2,16
    core.seed_all(cfg.seed)
    model=ProtectedSlimmableJSCC(cfg,refine_width,refine_depth,adapter_rank).to(core.DEVICE)
    if args.source_run:
        model.load_state_dict(weights,strict=True) # Exact V74 supernet, including learned narrow adapters.
        source_metadata=args.source_run/'source_import.json'
        if source_metadata.exists():
            inherited=json.loads(source_metadata.read_text(encoding='utf-8'))
            if inherited.get('classifier',core.evaluator_signature(classifier))!=core.evaluator_signature(classifier):raise ValueError('Source evaluator mismatch')
    elif cfg.profile!='debug':raise ValueError('A measured source checkpoint is required')
    del weights
    if args.receiver!='source':model.receiver=cfg.receiver=args.receiver
    cfg.val_images,cfg.final_test_images,cfg.test_repeats=args.validation_images,args.test_images,args.test_repeats
    cfg.semantic_images=cfg.batch
    torch.backends.cudnn.benchmark=args.cudnn_benchmark and core.DEVICE.type=='cuda'
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    initial=core.cpu_state(model)
    recipe_args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('phase','preflight_only')}
    recipe=dict(version='7.5',args=recipe_args,trials={n:TRIALS[n] for n in args.trials.split(',')},source=imported,
        initial_model_digest=core.model_digest(model),classifier=core.evaluator_signature(classifier),
        implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    recipe=json.loads(json.dumps(recipe));fingerprint=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    with core.server_run_lock(root),core.server_log(root):
        settings=root/'experiment_settings.json'
        if settings.exists() and json.loads(settings.read_text(encoding='utf-8'))!=recipe:raise ValueError('Experiment settings changed; use a new run name')
        write_json(recipe,settings);write_json(dict(**asdict(cfg),data_split_seed=source_split_seed),root/'config.json');write_json(environment,root/'environment.json')
        write_json(imported,root/'source_import.json')
        data_cfg=copy.copy(cfg);data_cfg.seed=source_split_seed
        data=core.get_data(data_cfg)
        write_json(dict(original_data_split_seed=source_split_seed,optimization_seed=args.seed,
            original_training_validation_membership_preserved=True),root/'split_policy.json')
        split=partitions(data,args.validation_images);write_json(split,root/'neural_validation_partitions.json')
        if args.preflight_only:return dict(root=str(root),preflight=preflight(model,classifier,data,cfg,args))
        selected_path=root/'transceiver/selected.pt';record=root/'transceiver/selection.json'
        if core.checkpoint_exists(selected_path) and record.exists():
            saved=core.safe_load(selected_path)
            if saved['fingerprint']!=fingerprint:raise ValueError('Selected checkpoint recipe mismatch')
            model.load_state_dict(saved['model']);chosen=json.loads(record.read_text(encoding='utf-8'))
            if core.model_digest(model)!=chosen['selected_model_digest']:raise RuntimeError('Selected checkpoint digest mismatch')
        elif args.phase in ('control','evaluate'):raise FileNotFoundError('Run --phase train or all first')
        else:
            chosen=training(model,classifier,data,cfg,args,initial,split,fingerprint)
            if args.phase=='pilot':return dict(root=str(root),**chosen)
        for p in model.parameters():p.requires_grad_(False);p.grad=None
        model.eval();result=dict(root=str(root),version='7.5',training_selection=chosen,exact_paper_reproduction=False)
        if args.phase in ('all','control'):
            with stable_evaluation():result['safe_bo']=controller_studies(model,classifier,data,cfg,args,fingerprint)
        if args.phase in ('all','evaluate'):result['evaluation']=evaluate(model,classifier,data,cfg,args)
        write_json(result,root/f'v75_result_{args.phase}.json');return result
