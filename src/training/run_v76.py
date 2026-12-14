#!/usr/bin/env python3
"""H200 V76: task-preserving slimmable decoder repair and empirical Safe BO."""
import argparse
import copy
from dataclasses import fields, asdict
import json
import os
import platform
from pathlib import Path
import re
import signal
import time
import traceback
from device_bootstrap import prepare_server_environment
from v76_io import bootstrap_legacy, read, write, file_sha, fingerprint

RUN_OWNED = False


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    home = Path(__file__).resolve().parent
    p.add_argument('--profile',choices=['research','debug'],default='research')
    p.add_argument('--gpu',default='2')
    p.add_argument('--expected-gpu',default='H200')
    p.add_argument('--project-root',type=Path,default=home)
    p.add_argument('--run-name',default='v76_cuda_fix_gpu2_seed2026')
    p.add_argument('--source-run',type=Path,default=home.parent/'v75/runs/v75_research_h200_gpu2_seed2026')
    p.add_argument('--base-run',type=Path,default=home.parent/'v6/runs/v6_research_awgn_h200_gpu3')
    p.add_argument('--data',type=Path,default=Path('/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz'))
    p.add_argument('--cache-root',type=Path,default=home.parent/'v6/data/cifar100')
    p.add_argument('--phase',choices=['all','train','control','evaluate'],default='all')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--safety-target',choices=['mean','batch'],default='mean',
        help='mean: expected QoS, log every raw batch miss; batch: add predictive margins and abort any raw miss')
    p.add_argument('--bo-study',choices=['both','fixed','diagnostic'],default='both')
    p.add_argument('--bo-snrs',default='15,20')
    p.add_argument('--bo-latency-scope',choices=['transceiver_processing','end_to_end'],default='transceiver_processing')
    for name,value in [('micro-batch',256),('effective-batch',256),('workers',4),('cpu-threads',8),
        ('seed',2026),('pilot-epochs',8),('continue-epochs',72),('polish-epochs',24),
        ('minimum-epochs',8),('patience-checks',3),('validation-every',4),
        ('validation-images',384),('validation-repeats',1),('confirm-repeats',2),
        ('rates-per-step',2),('crop-padding',0),('semantic-width',128),('log-every',20),
        ('controller-runs',3),('controller-rounds',100),('max-queries-per-action',6),
        ('calibration-repeats',2),('seed-repeats',3),('online-repeats',2),
        ('certification-repeats',3),('latency-warmups',5),('latency-repeats',20),
        ('test-images',10000),('test-repeats',3)]:
        p.add_argument('--'+name,type=int,default=value)
    for name,value in [('adapter-lr',1e-4),('ema-decay',.995),('checkpoint-minutes',5.),
        ('bo-beta',3.2),('bo-psnr',31.),('bo-accuracy',.79),('diagnostic-accuracy',.77),
        ('bo-delay-ms',100.),('latency-weight',.005),('length-scale',.12),
        ('recommend-probability',.8),('symbol-rate',1e6)]:
        p.add_argument('--'+name,type=float,default=value)
    p.add_argument('--cache-transceiver-gpu',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--cudnn-benchmark',action=argparse.BooleanOptionalAction,default=True)
    return p


def validate(a):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',a.run_name) or '..' in a.run_name:
        raise ValueError('Run name must be one directory name')
    if a.profile=='debug':
        a.micro_batch,a.effective_batch,a.workers = 2,4,0
        a.pilot_epochs,a.continue_epochs,a.polish_epochs = 1,1,1
        a.minimum_epochs,a.validation_every,a.validation_images = 1,1,2
        a.validation_repeats,a.confirm_repeats,a.rates_per_step = 1,1,1
        a.semantic_width = 16
        a.controller_runs,a.controller_rounds,a.bo_snrs = 1,4,'15'
        a.calibration_repeats,a.seed_repeats,a.online_repeats,a.certification_repeats = 1,2,1,1
        a.latency_warmups,a.latency_repeats,a.test_images,a.test_repeats = 0,2,16,1
    positive = ('micro_batch','effective_batch','cpu_threads','pilot_epochs','continue_epochs',
        'minimum_epochs','patience_checks','validation_every','validation_images','validation_repeats',
        'confirm_repeats','rates_per_step','semantic_width','log_every','controller_runs','controller_rounds',
        'max_queries_per_action','calibration_repeats','seed_repeats','online_repeats',
        'certification_repeats','latency_repeats','test_images','test_repeats')
    if any(getattr(a,k)<1 for k in positive) or a.workers<0 or a.polish_epochs<0 or a.latency_warmups<0:
        raise ValueError('Invalid nonpositive budget')
    if a.effective_batch%a.micro_batch or a.micro_batch>a.effective_batch:
        raise ValueError('Effective batch must be a positive multiple of micro batch')
    if not 2<=a.validation_images<=750 or not 1<=a.rates_per_step<=4 or not 0<=a.crop_padding<=4:
        raise ValueError('Invalid validation/rate/augmentation budget')
    if a.semantic_width%8 or not 16<=a.semantic_width<=256:
        raise ValueError('Semantic width must be a multiple of eight in [16,256]')
    if not 0<a.adapter_lr<=.01 or not 0<a.ema_decay<1 or a.checkpoint_minutes<=0:
        raise ValueError('Invalid optimization setting')
    if a.bo_beta<3.2 or not 0<a.diagnostic_accuracy<=a.bo_accuracy<1 or a.bo_psnr<=0 or a.bo_delay_ms<=0:
        raise ValueError('Invalid QoS or confidence setting')
    if not 0<a.length_scale<=1 or not .5<=a.recommend_probability<1 or a.latency_weight<0 or a.symbol_rate<=0:
        raise ValueError('Invalid GP/recommendation setting')
    snrs = [float(x) for x in a.bo_snrs.split(',')]
    if not snrs or len(set(snrs))!=len(snrs) or any(not 0<=s<=20 for s in snrs):
        raise ValueError('SNR contexts must be distinct and in [0,20]')


def load_models(a,root):
    import torch
    import bpasdc_v6_engine as core
    from v76_model import SemanticSlimmableJSCC
    if a.profile=='debug':
        cfg,_ = core.server_config(core.server_parser().parse_args(['--profile','debug',
            '--gpu',str(a.gpu),'--project-root',str(root.parent)]))
        cfg.decoder_width = 64
        cfg.root = str(root)
        core.seed_all(a.seed)
        classifier = core.Classifier(True).to(core.DEVICE).eval()
        model = SemanticSlimmableJSCC(cfg,24,2,16,a.semantic_width).to(core.DEVICE)
        imported = dict(synthetic=True,paper_performance_claim=False)
        split_seed = cfg.seed
    else:
        source = a.source_run.expanduser().resolve()
        base = a.base_run.expanduser().resolve()
        selected = source/'transceiver/selected.pt'
        if not selected.is_file():
            raise FileNotFoundError('Pass --source-run with the original V75 transceiver/selected.pt: '+str(selected))
        record = read(source/'config.json')
        if record.get('profile')!='research':
            raise ValueError('Research source profile required')
        allowed = {f.name for f in fields(core.V6Config)}
        cfg = core.V6Config(**{k:v for k,v in record.items() if k in allowed})
        split_seed = record.get('data_split_seed',record['seed'])
        cfg.root = str(root)
        classifier = core.Classifier(False).to(core.DEVICE)
        classifier.load_state_dict(core.safe_load(base/'classifier/best.pt')['model'],strict=True)
        policy = core.safe_load(base/'classifier/evaluation_policy.pt')
        if policy['spec']['base_digest']!=core.model_digest(classifier):
            raise ValueError('Classifier weights and saved evaluation policy differ')
        classifier = core.EvaluationClassifier(classifier,policy['chosen'],a.micro_batch).to(core.DEVICE).eval()
        model = SemanticSlimmableJSCC(cfg,96,4,128,a.semantic_width).to(core.DEVICE)
        # No silent .prev or continued.pt substitution for the declared source.
        saved = torch.load(selected,map_location='cpu',weights_only=True)
        model.import_v75(saved['model'])
        metadata = source/'experiment_settings.json'
        if metadata.exists():
            expected = read(metadata).get('classifier')
            if expected and expected!=core.evaluator_signature(classifier):
                raise ValueError('Source transceiver and evaluation classifier mismatch')
        imported = dict(source_run=str(source),source_checkpoint=str(selected),
            source_checkpoint_sha256=file_sha(selected),source_weights_read_only=True,
            source_config_sha256=file_sha(source/'config.json'),
            classifier=core.evaluator_signature(classifier),original_data_split_seed=split_seed)
    for p in classifier.parameters():
        p.requires_grad_(False)
    if cfg.train_channel!='awgn':
        raise ValueError('This measured repair requires the compatible AWGN source')
    cfg.seed,cfg.batch,cfg.effective_batch,cfg.workers = a.seed,a.micro_batch,a.effective_batch,a.workers
    cfg.cache_transceiver_gpu = a.cache_transceiver_gpu and core.DEVICE.type=='cuda'
    cfg.cifar100_path,cfg.cifar_cache_root = str(a.data.expanduser()),str(a.cache_root.expanduser())
    cfg.decoder_policy,cfg.decoder_mode = 'slimmable','quality'
    teacher = copy.deepcopy(model).eval()
    teacher.semantic_enabled = False
    for p in teacher.parameters():
        p.requires_grad_(False)
    return cfg,model,classifier,teacher,split_seed,imported


def compute_profile(model,c,mode):
    import torch
    import bpasdc_v6_engine as core
    counts = dict(encoder=0,decoder=0)
    hooks = []
    def hook(name):
        def count(module,inputs,output):
            x = inputs[0]
            k = module.weight.shape[-1]
            macs = output.shape[0]*output.shape[2]*output.shape[3]*output.shape[1]*x.shape[1]*k*k
            side = 'decoder' if name.startswith(('decoder_','attention','budget_','refiner.','semantic_refine.')) else 'encoder'
            counts[side] += int(macs)
        return count
    for name,module in model.named_modules():
        if isinstance(module,(core.SlimConv,torch.nn.Conv2d)):
            hooks.append(module.register_forward_hook(hook(name)))
    try:
        model.eval()
        with model.budget(mode),torch.inference_mode():
            model(torch.zeros(1,3,32,32,device=core.DEVICE),c,15.,'awgn')
        counts['decoder'] += sum(m.last_attention_macs for m in model.modules()
            if isinstance(m,core.V5SpatialAttention))
    finally:
        for h in hooks:
            h.remove()
    return dict(c=c,mode=mode,encoder_macs=counts['encoder'],decoder_macs=counts['decoder'],
        decoder_widths=list(model.decoder_widths(c)) if model.decoder_mode==mode else None,
        semantic_width=model.semantic_refine.active_width(mode),
        semantic_refinement_enabled=model.semantic_enabled,
        scope='executed convolution and attention MACs; not wall-clock latency')


def preflight(model,teacher,classifier,data,cfg,a):
    import torch
    import bpasdc_v6_engine as core
    from v76_training import make_optimizer,update
    from v76_optimizer import optimizer_contract_probe,tensor_contract
    saved,rng = core.cpu_state(model),core.rng_state()
    evaluator_digest = core.model_digest(classifier)
    source_digest = core.model_digest(teacher)
    original = core.model_digest(model)
    optimizer_probe = optimizer_contract_probe(core.DEVICE)
    print('V76_OPTIMIZER_CHECK',json.dumps(optimizer_probe),flush=True)
    x,y = next(iter(core.loader(data['train'],cfg,batch=cfg.effective_batch)))
    x,y = x.to(core.DEVICE),y.to(core.DEVICE)
    identity = []
    model.eval()
    for mode in ('slim','balanced','quality'):
        with model.budget(mode),teacher.budget(mode):
            lhs = core.v5_inference(model,x,12,15.,cfg.train_channel,cfg,76001)
            rhs = core.v5_inference(teacher,x,12,15.,cfg.train_channel,cfg,76001)
            torch.testing.assert_close(lhs,rhs,atol=1e-6,rtol=1e-6)
            identity.append(dict(mode=mode,max_initial_error=float((lhs-rhs).abs().max())))
    recipe = dict(lr=a.adapter_lr,task_ratio=1.)
    optimizer,trainable = make_optimizer(model,recipe,'adapter')
    ema = core.EMA(model,a.ema_decay)
    if core.DEVICE.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    stats = update(model,teacher,classifier,ema,optimizer,x,y,cfg,a,recipe,0)
    adapter_contract = tensor_contract(optimizer)
    if not adapter_contract['passed']:
        raise RuntimeError('Adapter optimizer tensor contract failed: '+json.dumps(adapter_contract))
    step_seconds = time.monotonic()-started
    if stats['task_direction_dot'] < -1e-8:
        raise RuntimeError('Task-priority gradient projection failed')
    changed = core.model_digest(model)!=original
    if not changed:
        raise RuntimeError('Repair optimizer did not update the model')
    path = Path(cfg.root)/'preflight_write_read.pt'
    core.atomic_save(dict(model=core.cpu_state(model),optimizer=optimizer.state_dict(),rng=core.rng_state()),path)
    restored = core.safe_load(path)
    model.load_state_dict(restored['model'])
    model.load_state_dict(saved)
    core.restore_rng(rng)
    del optimizer,ema,restored
    if core.DEVICE.type=='cuda':
        torch.cuda.empty_cache()
    joint_recipe = dict(lr=a.adapter_lr*.5,task_ratio=2.)
    joint_optimizer,joint_trainable = make_optimizer(model,joint_recipe,'joint')
    joint_ema = core.EMA(model,a.ema_decay)
    started = time.monotonic()
    joint_stats = update(model,teacher,classifier,joint_ema,joint_optimizer,x,y,cfg,a,joint_recipe,0)
    joint_contract = tensor_contract(joint_optimizer)
    if not joint_contract['passed']:
        raise RuntimeError('Joint optimizer tensor contract failed: '+json.dumps(joint_contract))
    joint_seconds = time.monotonic()-started
    encoder_updated = not torch.equal(model.encoder_down.weight.detach().cpu(),saved['encoder_down.weight'])
    if joint_stats['task_direction_dot'] < -1e-8 or not encoder_updated:
        raise RuntimeError('Joint gradient/encoder update preflight failed')
    model.load_state_dict(saved)
    model.encoder_matches_teacher = True
    core.restore_rng(rng)
    if core.model_digest(model)!=original or core.model_digest(classifier)!=evaluator_digest or core.model_digest(teacher)!=source_digest:
        raise RuntimeError('Preflight failed to restore model or modified frozen evaluator/teacher')
    profiles = []
    for mode in ('slim','balanced','quality'):
        with model.budget(mode):
            profiles.append(compute_profile(model,12,mode))
    if not profiles[0]['decoder_macs']<profiles[1]['decoder_macs']<profiles[2]['decoder_macs']:
        raise RuntimeError('Decoder widths do not reduce executed MACs')
    report = dict(initial_identity=identity,trainable=trainable,optimizer_update_changed_model=changed,
        cuda_optimizer_fix=True,optimizer_probe=optimizer_probe,
        adapter_tensor_contract=adapter_contract,joint_tensor_contract=joint_contract,
        checkpoint_write_read_passed=True,model_restored=True,frozen_teacher_and_evaluator_unchanged=True,
        profiles=profiles,gradient_stats=stats,optimizer_step_seconds=step_seconds,
        joint_trainable=joint_trainable,joint_gradient_stats=joint_stats,
        joint_encoder_updated=encoder_updated,joint_optimizer_step_seconds=joint_seconds,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if core.DEVICE.type=='cuda' else 0.,
        h200_performance_claim=False)
    write(report,Path(cfg.root)/'preflight.json')
    return report


def run(a,device):
    global RUN_OWNED
    import torch
    import bpasdc_v6_engine as core
    from v76_control import make_splits,control
    from v76_training import training
    from v73_validation import stable_evaluation
    root = a.project_root.expanduser().resolve()/'runs'/a.run_name
    for source in (a.source_run,a.base_run):
        source = source.expanduser().resolve()
        if root==source or root.is_relative_to(source) or source.is_relative_to(root):
            raise ValueError('Output directory must be separate from source runs')
    root.mkdir(parents=True,exist_ok=True)
    cfg,model,classifier,teacher,split_seed,imported = load_models(a,root)
    environment = core.verify_torch_device(a,device)
    torch.backends.cudnn.benchmark = a.cudnn_benchmark and core.DEVICE.type=='cuda'
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg.amp = core.DEVICE.type=='cuda'
    arguments = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
                 if k not in ('phase','preflight_only')}
    recipe = dict(version='7.6-cuda-fix',args=arguments,source=imported,
        optimizer_backend='AdamW foreach; fused=False; exact parameter/gradient stride alignment',
        initial_model_digest=core.model_digest(model),classifier=core.evaluator_signature(classifier),
        runtime=dict(torch=str(torch.__version__),torchvision=str(core.torchvision.__version__),python=platform.python_version()),
        implementation={p.relative_to(Path(__file__).parent).as_posix():file_sha(p)
            for p in sorted(Path(__file__).parent.rglob('*.py')) if 'tests' not in p.parts},
        current_phase_disjoint_data=True,new_independent_generalization_claim=False)
    run_hash = fingerprint(recipe)
    with core.server_run_lock(root),core.server_log(root):
        settings = root/'settings.json'
        if settings.exists() and read(settings)!=recipe:
            raise ValueError('Settings changed: keep the command identical or choose a new --run-name')
        RUN_OWNED = True
        write(dict(status='running',phase=a.phase),root/'run_status.json')
        write(recipe,settings)
        write(dict(**asdict(cfg),data_split_seed=split_seed),root/'config.json')
        write(environment,root/'environment.json')
        data_cfg = copy.copy(cfg)
        data_cfg.seed = split_seed
        data = core.get_data(data_cfg)
        parts = make_splits(data,a.seed)
        write(parts,root/'phase_partitions.json')
        print('V76_PROTOCOL',json.dumps(dict(safety_target=a.safety_target,thresholds_unchanged=True,
            online_images=len(parts['online']),certification_unique_images=sum(map(len,parts['certificate'].values())),
            source_read_only=imported,output=str(root))),flush=True)
        if a.preflight_only:
            checked = preflight(model,teacher,classifier,data,cfg,a)
            write(dict(status='preflight_completed',phase=a.phase),root/'run_status.json')
            return dict(root=str(root),preflight_only=True,preflight=checked)
        classifier_digest = core.model_digest(classifier)
        selected = root/'transceiver/selected.pt'
        if core.checkpoint_exists(selected):
            checkpoint = core.safe_load(selected)
            if checkpoint['fingerprint']!=run_hash:
                raise ValueError('Selected checkpoint settings changed')
            model.load_state_dict(checkpoint['model'])
            model.semantic_enabled = checkpoint['functional_spec']['semantic_refinement_enabled']
            if checkpoint['digest']!=core.model_digest(model):
                raise ValueError('Selected checkpoint tensor digest mismatch')
            selection = checkpoint.get('selection')
            if selection is None:
                selection = read(root/'transceiver/selection.json')
            write(selection,root/'transceiver/selection.json')
        elif a.phase in ('control','evaluate'):
            raise FileNotFoundError('Run --phase train or --phase all first')
        else:
            selection = training(model,teacher,classifier,data,cfg,a,parts,run_hash)
        del teacher
        if core.DEVICE.type=='cuda':
            torch.cuda.empty_cache()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        model.eval()
        result = dict(root=str(root),phase=a.phase,training_selection=selection,
            exact_paper_reproduction=False,new_independent_generalization_claim=False)
        if a.phase in ('all','control'):
            with stable_evaluation():
                result['safe_bo'] = control(model,classifier,data,cfg,a,parts,run_hash)
        if a.phase in ('all','evaluate'):
            from v73_pipeline import evaluate
            result['evaluation'] = evaluate(model,classifier,data,cfg,a)
        if core.model_digest(classifier)!=classifier_digest:
            raise RuntimeError('Frozen classifier changed')
        if imported.get('source_checkpoint') and file_sha(imported['source_checkpoint'])!=imported['source_checkpoint_sha256']:
            raise RuntimeError('Original source checkpoint changed')
        write(result,root/('result_'+a.phase+'.json'))
        write(dict(status='completed',phase=a.phase,source_fallback=selection['source_fallback']),root/'run_status.json')
        return result


def main():
    a = parser().parse_args()
    validate(a)
    device = prepare_server_environment(a) # before any torch import
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    bootstrap_legacy()
    import torch
    import bpasdc_v6_engine as core
    torch.set_num_threads(a.cpu_threads)
    core.seed_all(a.seed)
    signal.signal(signal.SIGINT,core.request_stop)
    signal.signal(signal.SIGTERM,core.request_stop)
    root = a.project_root.expanduser().resolve()/'runs'/a.run_name
    code = 0
    try:
        result = run(a,device)
        print('V76_COMPLETE',json.dumps(dict(root=result['root'],phase=a.phase,
            preflight_only=a.preflight_only,improved=result.get('training_selection',{}).get('improved'))),flush=True)
    except KeyboardInterrupt:
        print('V76_STOPPED: rerun the same command to resume the latest saved progress.',flush=True)
        if RUN_OWNED and root.exists():
            write(dict(status='interrupted',phase=a.phase),root/'run_status.json')
        code = 130
    except Exception:
        if RUN_OWNED and root.exists():
            write(dict(error=traceback.format_exc(),phase=a.phase),root/'failure.json')
            write(dict(status='failed',phase=a.phase),root/'run_status.json')
        raise
    finally:
        if RUN_OWNED and root.exists() and (root/'settings.json').exists():
            from audit_v76_run import audit
            print('V76_DIAGNOSTICS',str(audit(root)),flush=True)
    return code


if __name__=='__main__':
    raise SystemExit(main())

