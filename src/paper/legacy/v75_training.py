"""Successive halving on real validation; no mandatory anchoring to a weak teacher."""
import copy
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import bpasdc_v6_engine as core
from v7_io import write_json
from v73_losses import training_rates,paired_augmentation,visible_image
from v74_model import configure_trainable,protected_digest
from v74_training import observations,point_comparison


TRIALS={
    'mse_low':dict(lr=3e-5,encoder_factor=1.,log_mix=0.,task_ratio=0.),
    'mse_high':dict(lr=1e-4,encoder_factor=1.,log_mix=0.,task_ratio=0.),
    'log_mix':dict(lr=5e-5,encoder_factor=1.,log_mix=.25,task_ratio=0.),
    'semantic':dict(lr=5e-5,encoder_factor=1.,log_mix=0.,task_ratio=.1),
    'log_semantic':dict(lr=5e-5,encoder_factor=1.,log_mix=.25,task_ratio=.1),
    'decoder_only':dict(lr=1e-4,encoder_factor=0.,log_mix=0.,task_ratio=0.),
}


def quality_metrics(obs):
    q=obs[(obs.decoder_mode=='quality') & (obs.c<=24)]
    return dict(psnr_db=float(q.psnr_db.mean()),accuracy=float(q.correct.mean()),
                score=float(q.psnr_db.mean()+20*q.correct.mean()))


def rank_candidate(source,candidate,cfg,scope):
    p=point_comparison(source,candidate,cfg)
    focus=p[(p.c<=24) & ((p.decoder_mode=='quality') if scope=='quality' else (p.decoder_mode!='quality'))]
    if focus.empty:raise ValueError('Missing validation scope')
    psnr=float(focus.psnr_change_db.mean());acc=float(focus.accuracy_change_pp.mean())
    seed=p[(p.c==48)&(p.decoder_mode=='quality')]
    guard=bool(psnr>=-.20 and acc>=-.5 and float(focus.psnr_change_db.min())>=-1.
        and float(focus.accuracy_change_pp.min())>=-5.
        and (seed.empty or float(seed.accuracy_change_pp.min())>=-1.))
    gain=bool((psnr>=.1 and acc>=-.2) or (acc>=.3 and psnr>=-.05))
    return dict(score=float(focus.mean_image_psnr_db_candidate.mean()+20*focus.accuracy_candidate.mean()),
        psnr_gain_db=psnr,accuracy_gain_pp=acc,regression_guard_passed=guard,
        practical_gain=bool(guard and gain),scope=scope,
        guard_is_not_a_deployment_certificate=True)


def optimizer_for(model,recipe,scope):
    report=configure_trainable(model,'quality' if scope=='quality' else 'width')
    enc=[];other=[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if name.startswith(('shared.','encoder_','latent_head.')):
            if recipe['encoder_factor']==0:p.requires_grad_(False)
            else:enc.append(p)
        else:other.append(p)
    groups=[]
    if enc:groups.append(dict(params=enc,lr=recipe['lr']*recipe['encoder_factor']))
    if other:groups.append(dict(params=other,lr=recipe['lr']))
    report['encoder_trainable']=bool(enc)
    return torch.optim.AdamW(groups,weight_decay=1e-6,**({'fused':True} if core.DEVICE.type=='cuda' else {'foreach':True})),report


def distortion(rec,x,mix):
    mse=(rec.float()-x.float()).square().flatten(1).mean(1)
    # Preserve an MSE component. The log component directly rewards per-image PSNR.
    # Gradient balancing avoids arbitrary loss scale differences between recipes.
    linear=mse.mean()
    if mix==0:return linear
    return (1-mix)*linear+mix*(mse.detach().mean()*torch.log(mse.clamp_min(1e-8)).mean())


def update(model,teacher,classifier,ema,opt,x,y,cfg,args,recipe,scope,step):
    model.train();classifier.eval();opt.zero_grad(set_to_none=True)
    rates=training_rates(step,args.rates_per_step)
    modes=('quality',) if scope=='quality' else ('slim','balanced')
    loss_total=0.;semantic_total=0.
    for lo in range(0,len(x),cfg.batch):
        xi=paired_augmentation(x[lo:lo+cfg.batch].to(core.DEVICE,non_blocking=True),args.crop_padding)
        yi=y[lo:lo+cfg.batch].to(core.DEVICE,non_blocking=True)
        # All SNRs remain represented, with 25% additional mass on the control regime.
        snr=torch.rand(len(xi),device=xi.device)*20
        snr=torch.where(torch.rand_like(snr)<.25,torch.where(torch.rand_like(snr)<.5,15.,20.),snr)
        noise=torch.randn(len(xi),32*48,2,device=xi.device)
        h=torch.randn(len(xi),1,2,device=xi.device)/math.sqrt(2)
        pn=torch.randn(len(xi),cfg.pilot_symbols,2,device=xi.device)
        clean_logits=None
        if recipe['task_ratio']>0:
            with torch.no_grad(),torch.autocast(core.DEVICE.type,enabled=False):clean_logits=classifier(xi.float()).detach()
        for c in rates:
            received=receiver_snr=target=None
            if scope=='width':
                with torch.no_grad(),core.v5_amp(cfg):
                    latent=model.encode(model.features(xi,snr),c,snr)
                    if model.receiver=='pilot_mmse':received,receiver_snr,_=core.receive_with_pilots(latent,snr,cfg.train_channel,cfg.pilot_symbols,noise[:,:32*c],h,pn)
                    else:received,receiver_snr=core.wireless_channel(latent,snr,cfg.train_channel,noise[:,:32*c],h),snr
                    with teacher.budget('quality'):target=teacher.decode(received,c,receiver_snr).detach()
            for mode in modes:
                with model.budget(mode),core.v5_amp(cfg):
                    rec=(model.decode(received,c,receiver_snr) if scope=='width' else
                        model(xi,c,snr,cfg.train_channel,noise[:,:32*c],h,pn)).float()
                    pixel=distortion(rec,xi,recipe['log_mix'])
                    if target is not None:pixel=pixel+args.width_teacher_weight*F.mse_loss(rec,target.float())
                fraction=len(xi)/len(x)/len(rates)/len(modes)
                if recipe['task_ratio']>0:
                    # Frozen classifier is a training loss only; no teacher/clean input at inference.
                    with torch.autocast(core.DEVICE.type,enabled=False):
                        logits=classifier(visible_image(rec.float()))
                        semantic=F.cross_entropy(logits,yi)+.5*F.kl_div(
                            F.log_softmax(logits/2,1),F.softmax(clean_logits/2,1),reduction='batchmean')*4
                    r=torch.autograd.grad(pixel,rec,retain_graph=True)[0].float()
                    s=torch.autograd.grad(semantic,rec)[0].float()
                    scale=(recipe['task_ratio']*r.flatten(1).norm(dim=1)/s.flatten(1).norm(dim=1).clamp_min(1e-20)).clamp(max=100.)
                    grad=r+s*scale[:,None,None,None]
                    if not torch.isfinite(grad).all():raise FloatingPointError('Nonfinite output gradient')
                    rec.backward(grad*fraction);semantic_total+=float(semantic.detach())*fraction
                else:(pixel*fraction).backward()
                loss_total+=float(pixel.detach())*fraction
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    opt.step();ema.update(model);model.decoder_mode='quality'
    return dict(loss=loss_total,semantic_loss=semantic_total,gradient_norm=float(norm),rates=rates,scope=scope)


def train_trial(model,classifier,data,cfg,args,folder,recipe,scope,baseline,indices,fingerprint,target_epochs,horizon,stop_after_updates=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    spec=dict(fingerprint=fingerprint,recipe=recipe,scope=scope,horizon=horizon)
    opt,trainable=optimizer_for(model,recipe,scope);ema=core.EMA(model,args.ema_decay)
    teacher=copy.deepcopy(model).eval() if scope=='width' else None
    if teacher is not None:
        for p in teacher.parameters():p.requires_grad_(False)
    protected=protected_digest(model) if scope=='width' else None
    initial_lrs=[g['lr'] for g in opt.param_groups]
    epoch=cursor=step=0;best_score=-float('inf');history=[];total=0.
    if core.checkpoint_exists(folder/'last.pt'):
        saved=core.safe_load(folder/'last.pt')
        if saved['spec']!=spec:raise ValueError('Trial recipe changed; use a new run')
        model.load_state_dict(saved['model']);ema.model.load_state_dict(saved['ema']);opt.load_state_dict(saved['optimizer'])
        epoch,cursor,step=[saved[k] for k in ('epoch','cursor','step')]
        best_score,history,total=saved['best_score'],saved['history'],saved['total']
        core.restore_rng(saved['rng'])
        print('V75_RESUME',str(folder),'epoch',epoch,'cursor',cursor,flush=True)
    if target_epochs<epoch:raise ValueError('Cannot reduce the completed training budget')
    ds=core.training_plain_data(data);per_epoch=math.ceil(len(ds)/cfg.effective_batch)
    saved_at=time.monotonic();call_steps=0
    def save():
        if scope=='width' and (protected_digest(model)!=protected or protected_digest(ema.model)!=protected):raise RuntimeError('Width step changed maximum path')
        core.atomic_save(dict(spec=spec,model=core.cpu_state(model),ema=core.cpu_state(ema.model),optimizer=opt.state_dict(),
            epoch=epoch,cursor=cursor,step=step,best_score=best_score,history=history,total=total,rng=core.rng_state()),folder/'last.pt')
        print('V75_CHECKPOINT',str(folder/'last.pt'),'epoch',epoch,'cursor',cursor,flush=True)
    while epoch<target_epochs:
        started=time.monotonic()
        for x,y in core.epoch_loader(ds,cfg,epoch,cursor):
            progress=step/max(1,per_epoch);warm=min(3.,horizon/4)
            multiplier=(.2+.8*progress/max(warm,1e-8)) if progress<warm else (
                .05+.95*.5*(1+math.cos(math.pi*min(1.,(progress-warm)/max(1.,horizon-warm)))))
            for group,lr in zip(opt.param_groups,initial_lrs):group['lr']=lr*multiplier
            stat=update(model,teacher,classifier,ema,opt,x,y,cfg,args,recipe,scope,step)
            cursor+=len(x);step+=1;call_steps+=1;total+=stat['loss']*len(x)
            if step%args.log_every==0 or cursor>=len(ds):print('V75_PROGRESS',json.dumps(dict(trial=folder.name,epoch=epoch+1,images=cursor,**stat)),flush=True)
            if stop_after_updates is not None and call_steps>=stop_after_updates:
                save();raise InterruptedError('Deliberate resumability test')
            if core.STOP_REQUESTED or time.monotonic()-saved_at>=args.checkpoint_minutes*60:
                save();saved_at=time.monotonic()
                if core.STOP_REQUESTED:raise KeyboardInterrupt('Completed optimizer update saved')
        train_seconds=time.monotonic()-started
        # Always validate at pilot boundary and at final continuation boundary.
        if epoch==0 or (epoch+1)%args.validation_every==0 or epoch+1==target_epochs:
            for label,candidate in [('raw',model),('ema',ema.model)]:
                obs=observations(candidate,classifier,data,cfg,indices,args.validation_repeats,
                    ('quality',) if scope=='quality' else ('slim','balanced','quality'))
                evidence=rank_candidate(baseline,obs,cfg,scope)
                row=dict(epoch=epoch+1,source=label,**evidence);history.append(row)
                point_comparison(baseline,obs,cfg).to_csv(folder/f'points_{epoch+1:04d}_{label}.csv',index=False)
                # Pilots always promote measured candidates, even when source initially scores better.
                # Final source fallback happens once after continuation, never skips long training.
                if evidence['score']>best_score:
                    best_score=evidence['score']
                    core.atomic_save(dict(model=core.cpu_state(candidate),epoch=epoch+1,report=row),folder/'best.pt')
                print('V75_VALIDATION',json.dumps(dict(trial=folder.name,**row)),flush=True)
        epoch+=1;cursor=0
        print('V75_EPOCH',json.dumps(dict(trial=folder.name,epoch=epoch,target=target_epochs,horizon=horizon,
            loss=total/len(ds),training_seconds=train_seconds,source_images_per_second=len(ds)/max(train_seconds,1e-9))),flush=True)
        total=0.;save();saved_at=time.monotonic()
        if core.STOP_REQUESTED:raise KeyboardInterrupt('Epoch saved')
    chosen=core.safe_load(folder/'best.pt');model.load_state_dict(chosen['model'])
    report=dict(spec=spec,completed_epochs=epoch,best_epoch=chosen['epoch'],best=chosen['report'],
        trainable=trainable,protected_quality=(scope=='width'),no_pilot_improvement_gate=True)
    write_json(report,folder/'report.json')
    return report
