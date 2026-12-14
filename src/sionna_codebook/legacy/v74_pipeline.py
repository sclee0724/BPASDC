"""Always run quality repair and width adaptation; retain reviewable candidates."""
import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import torch
import bpasdc_v6_engine as core
from v7_io import write_json
from v7_pipeline import load_source
from v73_model import MODES
from v73_validation import partitions,metrics,paired_evidence,stable_evaluation
from v73_pipeline import evaluate as base_evaluate,atomic_csv
from v74_model import ProtectedSlimmableJSCC,protected_digest,executed_compute
from v74_training import observations,train_stage,optimizer_for,update,point_comparison
from v74_control import controller_studies


def preflight(model,classifier,data,cfg,args,fingerprint):
    original=core.cpu_state(model);rng=core.rng_state()
    digest=core.model_digest(model);evaluator=core.model_digest(classifier)
    teacher=copy.deepcopy(model).eval()
    for p in teacher.parameters():p.requires_grad_(False)
    x,y=next(iter(core.epoch_loader(core.training_plain_data(data),cfg,0,0)))
    stats={}
    for kind,lr in [('quality',args.quality_lr),('width',args.width_lr)]:
        model.load_state_dict(original)
        opt,scope=optimizer_for(model,args,kind,lr);ema=core.EMA(model,args.ema_decay)
        protected=protected_digest(model)
        stats[kind]=update(model,teacher,classifier,ema,opt,x,y,cfg,args,kind,0,1)
        if kind=='width' and (protected_digest(model)!=protected or protected_digest(ema.model)!=protected):
            raise RuntimeError('Width update/EMA changed maximum-width path')
        stats[kind]['trainable_parameters']=scope['trainable_parameters']
        del opt,ema
    del teacher
    model.load_state_dict(original);model.eval();core.restore_rng(rng)
    if core.model_digest(model)!=digest or core.model_digest(classifier)!=evaluator:
        raise RuntimeError('Preflight did not preserve original model/evaluator')
    probe=Path(cfg.root)/'checkpoint_write_probe.pt'
    core.atomic_save(dict(fingerprint=fingerprint,tensor=torch.ones(1)),probe)
    assert torch.equal(core.safe_load(probe)['tensor'],torch.ones(1))
    result=dict(preflight_only=True,two_training_steps_passed=True,quality_path_protection_passed=True,
        original_state_restored=True,checkpoint_write_read_passed=True,stats=stats,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if core.DEVICE.type=='cuda' else 0.)
    write_json(result,Path(cfg.root)/'preflight.json');return result


def training(model,classifier,data,cfg,args,initial_state,split,fingerprint):
    root=Path(cfg.root)/'transceiver';root.mkdir(exist_ok=True)
    # Initial maximum width is the original V7 quality, without extra inference work.
    initial_quality=observations(model,classifier,data,cfg,split['tune'],args.validation_repeats,('quality',))
    atomic_csv(initial_quality,root/'source_quality_tuning.csv')
    quality=train_stage(model,classifier,data,cfg,args,'quality',initial_quality,split['tune'],fingerprint)
    if args.phase=='quality':return dict(phase='quality',stage=quality,full_training_skipped=False)
    # No pilot gate: this stage runs even if quality repair selected its baseline.
    before_width=observations(model,classifier,data,cfg,split['tune'],args.validation_repeats)
    atomic_csv(before_width,root/'before_width_tuning.csv')
    protected=protected_digest(model)
    widths=train_stage(model,classifier,data,cfg,args,'width',before_width,split['tune'],fingerprint)
    if protected_digest(model)!=protected:raise RuntimeError('Width training modified quality foundation')
    candidate_state=core.cpu_state(model);candidate_digest=core.model_digest(model)
    confirm_candidate=observations(model,classifier,data,cfg,split['confirm'],args.validation_repeats)
    model.load_state_dict(initial_state)
    initial_digest=core.model_digest(model)
    confirm_source=observations(model,classifier,data,cfg,split['confirm'],args.validation_repeats)
    model.load_state_dict(candidate_state)
    atomic_csv(confirm_candidate,root/'confirmation_candidate.csv')
    atomic_csv(confirm_source,root/'confirmation_source.csv')
    passed,evidence=paired_evidence(confirm_source,confirm_candidate,args)
    quality_passed,quality_evidence=paired_evidence(
        confirm_source[confirm_source.decoder_mode=='quality'],
        confirm_candidate[confirm_candidate.decoder_mode=='quality'],args)
    atomic_csv(point_comparison(confirm_source,confirm_candidate,cfg),root/'confirmation_points.csv')
    selection=dict(fingerprint=fingerprint,selected_model_digest=candidate_digest,
        initial_model_digest=initial_digest,source_retained=(candidate_digest==initial_digest),
        status='confirmed_gain' if passed else 'tuning_selected_research_candidate_unconfirmed',
        quality_improved=bool(quality_passed),quality_confirmation=quality_evidence,
        slimmable_improved=bool(passed and evidence['narrow_width_gain']),confirmation=evidence,
        trained_width_checkpoint_selected=(widths['best_epoch']>0),
        protected_quality_during_width_stage=True,stages=dict(quality=quality,width=widths),
        long_training_executed=True,canonical_test_used_for_selection=False,
        selection_scope='best tuning-selected research candidate; BO recommendations require separate QoS certification',
        unconfirmed_candidate_is_not_automatically_deployment_approved=True)
    core.atomic_save(dict(model=candidate_state,fingerprint=fingerprint,digest=candidate_digest),root/'selected.pt')
    write_json(selection,root/'selection.json')
    print('V74_SELECTION',json.dumps(selection),flush=True);return selection


def run(args,selection):
    environment=core.verify_torch_device(args,selection)
    name=args.run_name or f'v74_{args.profile}_h200_gpu{args.gpu}'
    root=args.project_root.expanduser().resolve()/'runs'/name
    for source in (args.source_run,args.base_run):
        if source:
            source=source.expanduser().resolve()
            if root==source or root.is_relative_to(source) or source.is_relative_to(root):
                raise ValueError('New output and original sources must use separate directories')
    root.mkdir(parents=True,exist_ok=True)
    cfg,weights,classifier,imported=load_source(args,root)
    if cfg.decoder_policy!='fixed' or cfg.train_channel!='awgn':raise ValueError('Use original compatible AWGN V7 source')
    if cfg.profile=='debug' and args.source_run is None:
        cfg.decoder_width=64;core.seed_all(cfg.seed)
        reference=core.DepthAdaptiveJSCC(cfg).to(core.DEVICE);weights=core.cpu_state(reference);del reference
    cfg.decoder_policy='slimmable';cfg.decoder_mode='quality'
    cfg.batch,cfg.effective_batch,cfg.workers=args.micro_batch,args.effective_batch,args.workers
    cfg.cache_transceiver_gpu=args.cache_transceiver_gpu and core.DEVICE.type=='cuda'
    if args.data:cfg.cifar100_path=str(args.data.expanduser())
    if args.cache_root:cfg.cifar_cache_root=str(args.cache_root.expanduser())
    if cfg.profile=='debug':
        cfg.batch=args.micro_batch=2;cfg.effective_batch=args.effective_batch=4
        cfg.workers=args.workers=0;args.refine_width,args.refine_depth,args.adapter_rank=24,2,16
        args.quality_epochs=args.width_epochs=args.minimum_quality_epochs=args.minimum_width_epochs=1
        args.quality_validation_every=args.width_validation_every=1
        args.semantic_images,args.validation_images,args.validation_repeats=2,4,1
        args.controller_runs,args.controller_rounds,args.controller_batch=1,5,16
        args.latency_warmups,args.latency_repeats=0,2
        args.test_images,args.test_repeats,args.no_animation=16,1,True
        args.calibration_cs='6,24,48'
    cfg.val_images,cfg.final_test_images,cfg.test_repeats=args.validation_images,args.test_images,args.test_repeats
    cfg.semantic_images=args.semantic_images
    torch.backends.cudnn.benchmark=args.cudnn_benchmark and core.DEVICE.type=='cuda'
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    core.seed_all(cfg.seed)
    model=ProtectedSlimmableJSCC(cfg,args.refine_width,args.refine_depth,args.adapter_rank).to(core.DEVICE)
    imported['width_transfer']=model.import_source(weights);del weights
    initial_state=core.cpu_state(model);imported['initial_model_digest']=core.model_digest(model)
    if args.source_run and (args.source_run/'source_import.json').exists():
        source_meta=json.loads((args.source_run/'source_import.json').read_text(encoding='utf-8'))
        if source_meta.get('classifier',core.evaluator_signature(classifier))!=core.evaluator_signature(classifier):
            raise ValueError('Source/evaluation classifier mismatch')
    training_keys=['micro_batch','effective_batch','semantic_images','quality_epochs','width_epochs','quality_lr','width_lr',
        'minimum_quality_epochs','minimum_width_epochs','encoder_lr_factor','task_gradient_ratio','teacher_pixel_weight',
        'rates_per_step','crop_padding','adapter_rank','refine_width','refine_depth','warmup_epochs','ema_decay',
        'quality_validation_every','width_validation_every','validation_images','validation_repeats','patience_checks',
        'psnr_loss_budget','min_psnr_gain_db','min_accuracy_gain_pp']
    width_profiles={}
    for mode in MODES:
        with model.budget(mode):width_profiles[mode]=list(model.decoder_widths(48))
    recipe=dict(version='7.4-protected-width-training-residual-gp',source=imported,
        base_config_sha256=hashlib.sha256((args.base_run/'config.json').read_bytes()).hexdigest() if args.base_run else None,
        training={k:getattr(args,k) for k in training_keys},
        architecture=dict(widths=width_profiles,
            shared_prefix=True,deep_budget_adapters=True,attention_heads='preserved dimension, variable head count',
            fixed_teacher_is_training_only=True),
        data=dict(path=cfg.cifar100_path,cache=cfg.cifar_cache_root),
        runtime=dict(torch=torch.__version__,device=str(core.DEVICE),gpu=environment.get('uuid'),
            amp=cfg.amp,tf32=False,workers=cfg.workers,cpu_threads=args.cpu_threads),
        implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))})
    recipe=json.loads(json.dumps(recipe));fingerprint=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    frozen=root/'training_settings.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8'))!=recipe:
        raise ValueError('Source/training/runtime changed; preserve old run and use a new run name')
    with core.server_run_lock(root),core.server_log(root):
        write_json(recipe,frozen)
        write_json(dict(**asdict(cfg),effective_training_v74=recipe['training']),root/'config.json')
        write_json(environment,root/'environment.json');write_json(imported,root/'source_import.json')
        data=core.get_data(cfg)
        compute=[executed_compute(model,48,m) for m in MODES]
        write_json(dict(profiles=compute,depth_preserved=True,teacher_in_deployment=False),root/'decoder_width_execution.json')
        print('V74_WIDTHS',json.dumps(compute),flush=True)
        split=partitions(data,args.validation_images);write_json(split,root/'neural_validation_partitions.json')
        if args.preflight_only:return preflight(model,classifier,data,cfg,args,fingerprint)
        chosen=root/'transceiver/selected.pt';record=root/'transceiver/selection.json'
        if core.checkpoint_exists(chosen) and record.exists():
            state=core.safe_load(chosen)
            if state['fingerprint']!=fingerprint:raise ValueError('Selected checkpoint recipe mismatch')
            model.load_state_dict(state['model']);selected=json.loads(record.read_text(encoding='utf-8'))
            if selected['selected_model_digest']!=core.model_digest(model):raise ValueError('Selected checkpoint digest mismatch')
        elif args.phase in ('control','evaluate'):
            raise FileNotFoundError('Run --phase train or all first')
        else:
            selected=training(model,classifier,data,cfg,args,initial_state,split,fingerprint)
            if args.phase=='quality':return dict(root=str(root),version='7.4',**selected)
        for p in model.parameters():p.requires_grad_(False);p.grad=None
        model.eval()
        result=dict(version='7.4',root=str(root),training_selection=selected,
            quality_improved=selected['quality_improved'],slimmable_improved=selected['slimmable_improved'],
            gpu=environment.get('uuid'),execution_device=str(core.DEVICE),exact_paper_reproduction=False)
        if args.phase in ('all','control'):
            with stable_evaluation():result['safe_bo']=controller_studies(model,classifier,data,cfg,args,fingerprint)
        if args.phase in ('all','evaluate'):
            result['evaluation']=base_evaluate(model,classifier,data,cfg,args)
            result['evaluation']['architecture']='protected full-depth prefix decoder + budget-specific deep adapters; variable width'
            write_json(result['evaluation'],root/'evaluation/evaluation_summary.json')
        write_json(result,root/f'v74_result_{args.phase}.json');return result
