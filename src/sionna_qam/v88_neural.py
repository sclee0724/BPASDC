"""Measure only missing contexts with the exact frozen V87 source weights."""
import copy
from dataclasses import fields
import math
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from lab_bank import roles_for_ids,atomic_npz
from lab_gp import domain
from lab_data import digest
from v76_io import bootstrap_legacy,read,write,file_sha


def context_values(context):
    for channel in ('awgn','rayleigh'):
        if context.startswith(channel):
            snr=float(context[len(channel):])
            if not -10<=snr<=30:raise ValueError('Unsupported SNR')
            return channel,snr
    raise ValueError('Context must be awgn15, rayleigh20, ...')


def load_frozen(a):
    from device_bootstrap import prepare_server_environment
    boot=SimpleNamespace(profile=a.profile,gpu=a.gpu,expected_gpu=a.expected_gpu,cpu_threads=a.cpu_threads,workers=0,micro_batch=a.batch_size)
    hardware=prepare_server_environment(boot)
    bootstrap_legacy()
    import torch
    import bpasdc_v6_engine as core
    from v76_model import SemanticSlimmableJSCC
    torch.set_num_threads(a.cpu_threads)
    output=a.output.resolve();source=a.source_run.expanduser().resolve();base=a.base_run.expanduser().resolve()
    for p in (source,base):
        if output==p or output.is_relative_to(p) or p.is_relative_to(output):raise ValueError('Output must be separate from source weights')
    if a.profile=='debug':
        cfg,_=core.server_config(core.server_parser().parse_args(['--profile','debug']))
        cfg.decoder_width=64;model=SemanticSlimmableJSCC(cfg,24,2,16,16).to(core.DEVICE)
        classifier=core.Classifier(True).to(core.DEVICE);seed=2026;provenance={'debug_random_weights':True}
    else:
        record=read(source/'config.json');settings=read(source/'settings.json');selection=read(source/'transceiver/selection.json')
        if record['profile']!='research':raise ValueError('Research source required')
        allowed={f.name for f in fields(core.V6Config)}
        cfg=core.V6Config(**{k:v for k,v in record.items() if k in allowed})
        seed=record.get('data_split_seed',record['seed'])
        model=SemanticSlimmableJSCC(cfg,96,4,128,settings['args']['semantic_width']).to(core.DEVICE)
        checkpoint=torch.load(source/'transceiver/selected.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model'],strict=True)
        model.semantic_enabled=checkpoint.get('functional_spec',selection['functional_spec'])['semantic_refinement_enabled']
        if core.model_digest(model)!=selection['selected_model_digest']:raise ValueError('Selected checkpoint/model digest mismatch')
        classifier=core.Classifier(False).to(core.DEVICE)
        classifier.load_state_dict(core.safe_load(base/'classifier/best.pt')['model'],strict=True)
        policy=core.safe_load(base/'classifier/evaluation_policy.pt')
        if policy['spec']['base_digest']!=core.model_digest(classifier):raise ValueError('Classifier policy/weights mismatch')
        classifier=core.EvaluationClassifier(classifier,policy['chosen'],a.batch_size).to(core.DEVICE)
        if core.evaluator_signature(classifier)!=settings['classifier']:raise ValueError('Frozen evaluator differs from V76')
        watched=[source/'transceiver/selected.pt',source/'config.json',source/'settings.json',
            source/'transceiver/selection.json',base/'classifier/best.pt',base/'classifier/evaluation_policy.pt']
        provenance=dict(files={str(p):file_sha(p) for p in watched},source_run=str(source),split_seed=seed)
    cfg.root=str(output);cfg.seed=seed;cfg.workers=0;cfg.batch=a.batch_size;cfg.amp=a.precision=='bf16' and core.DEVICE.type=='cuda'
    cfg.cifar100_path=str(a.data.expanduser());cfg.cifar_cache_root=str(a.cache_root.expanduser())
    model.eval();classifier.eval()
    for net in (model,classifier):
        for p in net.parameters():p.requires_grad_(False)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    return core,model,classifier,cfg,hardware,provenance


def pilot_cqi(torch,h,pn,snr,channel):
    """Receiver observation only. True h is used solely by physical simulator."""
    physical=h if channel=='rayleigh' else torch.tensor([1.,0.],device=pn.device).reshape(1,1,2)
    received=physical+pn*math.sqrt(10**(-snr/10)/2)
    estimate=received.mean(1)
    variance=(received-estimate[:,None]).square().sum(-1).mean(1)*pn.shape[1]/(pn.shape[1]-1)
    # An observation-based CQI. No nominal SNR/h is returned to detector.
    return (10*torch.log10(estimate.square().sum(-1).clamp_min(1e-8)/variance.clamp_min(1e-8))).clamp(-40,40)


def heldout_tensors(core,data,device):
    import torch
    ids=[];xx=[];yy=[]
    for split in ('val','gp_fit','gp_cal'):
        ds=data[split]
        for i in range(len(ds)):
            x,y=ds[i];xx.append(x);yy.append(y)
            ids.append('cifar_train:'+str(ds.indices[i]) if hasattr(ds,'indices') else split+':'+str(i))
    return torch.stack(xx).to(device),torch.tensor(yy,device=device),ids


def preflight(a):
    core,model,classifier,cfg,hardware,provenance=load_frozen(a)
    import torch
    x=torch.rand(2,3,32,32,device=core.DEVICE)
    before=core.model_digest(model)
    with torch.inference_mode():
        for mode in ('slim','balanced','quality'):
            with model.budget(mode):
                for c,channel,snr in ((6,'awgn',a.snr),(16,'awgn',a.snr),(48,'rayleigh',a.snr)):
                    y=core.v5_inference(model,x,c,snr,channel,cfg,770)
                    assert y.shape==x.shape and torch.isfinite(y).all()
                    assert classifier(y.float()).shape==(2,100)
    if core.model_digest(model)!=before:raise ValueError('Frozen inference changed model state')
    out=dict(status='passed',hardware=hardware,model_digest=before,source_read_only=provenance,
        training_performed=False,profile=a.profile)
    write(out,a.output/'preflight.json');return out


def build_bank(a):
    if a.profile=='debug':raise ValueError('Use --profile debug --preflight-only or --phase synthetic. Random weights are never a research score bank.')
    core,model,classifier,cfg,hardware,provenance=load_frozen(a)
    from lab_bank import FreshBank
    reference=FreshBank(a.reference_bank)
    reference_sha=file_sha(a.reference_bank/'manifest.json')
    if core.model_digest(model)!=reference.selected:raise ValueError('Frozen model differs from original V87 bank')
    if core.evaluator_signature(classifier)!=reference.spec['classifier']:raise ValueError('Frozen classifier differs from original bank')
    if a.batch_size!=reference.spec['batch_size'] or a.precision!=reference.spec['precision'] or a.draws!=reference.draws:
        raise ValueError('Keep batch size, precision and paired random draws identical to original bank')
    import torch
    data=core.get_data(cfg);x,y,ids=heldout_tensors(core,data,core.DEVICE)
    if ids!=reference.ids or roles_for_ids(ids,cfg.seed)!=reference.roles:raise ValueError('Held-out images/order/roles differ from original bank')
    contexts=a.contexts.split(',')
    if not contexts or len(set(contexts))!=len(contexts):raise ValueError('Distinct actual missing contexts required')
    if any(c in reference.contexts for c in contexts):raise ValueError('Do not remeasure already existing original contexts')
    for context in contexts:context_values(context)
    spec=dict(version='88-frozen-missing-contexts-1',model_digest=core.model_digest(model),
        classifier=core.evaluator_signature(classifier),source=provenance,contexts=contexts,draws=a.draws,
        ids=ids,roles=roles_for_ids(ids,cfg.seed),batch_size=a.batch_size,precision=a.precision,
        semantic_refinement_enabled=model.semantic_enabled,hardware=hardware,
        latency_warmups=a.latency_warmups,latency_repeats=a.latency_repeats,
        code={name:file_sha(Path(__file__).parent/name) for name in ('v88_neural.py','lab_bank.py','v76_model.py')},
        legacy_code={p.name:file_sha(p) for p in sorted((Path(__file__).parent/'legacy').glob('*.py'))},
        reference_bank_manifest_sha256=reference_sha,reference_bank_fingerprint=reference.sha256,
        canonical_test_images_used=False,previous_validation_exposure_possible=True)
    # previous_visible_devices is incidental shell state, not scientific provenance.
    spec['hardware'].pop('previous_visible_devices',None)
    root=a.output/'measurement_bank';path=root/'manifest.json';root.mkdir(parents=True,exist_ok=True)
    manifest=read(path) if path.exists() else dict(spec=spec,cells={},timing={},complete=False)
    if manifest['spec']!=spec:raise ValueError('Source/precision/GPU/data settings changed: choose a new --output')
    write(manifest,path);counter=0;total=len(contexts)*129*a.draws;started=time.monotonic()
    timing_args=SimpleNamespace(latency_warmups=a.latency_warmups,latency_repeats=a.latency_repeats,symbol_rate=1e6)
    with torch.inference_mode():
        for context in contexts:
            channel,snr=context_values(context)
            for arm in domain():
                key=arm['key'];c=arm['c'];timing_key=f'{context}/{key}'
                with model.budget(arm['mode']):
                    if timing_key not in manifest['timing']:
                        manifest['timing'][timing_key]=core.v5_latency_measurement(model,x[:1],c,snr,channel,cfg,timing_args,770000)
                        write(manifest,path)
                    for draw in range(a.draws):
                        name=f'{context}/{key}/{draw:02d}.npz';target=root/name;counter+=1
                        if name in manifest['cells']:
                            if file_sha(target)!=manifest['cells'][name]['sha256']:raise ValueError('Cached cell corrupted: '+name)
                            continue
                        psnr=[];correct=[];cqi=[]
                        for start in range(0,len(x),a.batch_size):
                            xi=x[start:start+a.batch_size];yi=y[start:start+a.batch_size]
                            # Same full-width random draw for every action and context.
                            # Context changes affect only the physical channel transform.
                            seed=77000000+draw*1000003+start*17
                            noise,h,pn=core.radio_draws(len(xi),48,core.DEVICE,seed,model.pilot_symbols)
                            with core.v5_amp(cfg):
                                image=model(xi,c,snr,channel,noise[:,:32*c].contiguous(),h,pn).float()
                            psnr.extend(core.psnr_each(xi,image).cpu().tolist())
                            with torch.autocast(core.DEVICE.type,enabled=False):
                                correct.extend((classifier(image.float()).argmax(1)==yi).to(torch.uint8).cpu().tolist())
                            cqi.extend(pilot_cqi(torch,h,pn,snr,channel).cpu().tolist())
                        atomic_npz(target,psnr=np.asarray(psnr,np.float32),correct=np.asarray(correct,np.uint8),
                            pilot_cqi=np.asarray(cqi,np.float32),fingerprint=np.array(digest(spec)))
                        manifest['cells'][name]=dict(sha256=file_sha(target),images=len(ids))
                        write(manifest,path)
                        elapsed=time.monotonic()-started
                        print('V88_NEURAL_CELL',dict(done=counter,total=total,context=context,action=key,draw=draw,
                            psnr=np.mean(psnr),accuracy=np.mean(correct),elapsed_seconds=elapsed),flush=True)
    if core.model_digest(model)!=spec['model_digest'] or core.evaluator_signature(classifier)!=spec['classifier']:
        raise ValueError('Frozen model/evaluator changed during measurement')
    for name,sha in provenance['files'].items():
        if file_sha(name)!=sha:raise ValueError('Source file changed during measurement: '+name)
    if file_sha(a.reference_bank/'manifest.json')!=reference_sha:raise ValueError('Original bank manifest changed')
    manifest['complete']=True;write(manifest,path)
    write(dict(status='completed',source_unchanged=True,model_unchanged=True,training_performed=False,
        neural_cells=len(manifest['cells']),unique_images=len(ids)),a.output/'measurement_status.json')
    return manifest
