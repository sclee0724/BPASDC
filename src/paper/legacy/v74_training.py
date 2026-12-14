"""Teacher-anchored quality repair, then exactly isolated width adaptation."""
import copy
import json
import math
import time
from pathlib import Path
import torch
from torch.nn import functional as F
import bpasdc_v6_engine as core
from v7_io import write_json
from v73_losses import paired_augmentation, reconstruction_loss, visible_image, training_rates
from v73_validation import stable_evaluation, grid, frame, metrics, paired_evidence
from v74_model import configure_trainable, protected_digest


@torch.no_grad()
def observations(model, classifier, data, cfg, indices, repeats=2, modes=('slim','balanced','quality')):
    from torch.utils.data import Subset
    model.eval();classifier.eval()
    key=tuple(indices)
    cache=getattr(cfg,'_v74_cache',{})
    if key not in cache:
        cache[key]=[(x.to(core.DEVICE),y.to(core.DEVICE)) for x,y in
                    core.loader(Subset(data['val'],indices),cfg,batch=cfg.batch)]
        cfg._v74_cache=cache
    rows=[]
    with stable_evaluation():
        for mode in modes:
            with model.budget(mode):
                for c,snr in grid(cfg):
                    for repeat in range(repeats):
                        offset=0
                        for batch,(x,y) in enumerate(cache[key]):
                            seed=cfg.seed+100000*repeat+1000*c+int(snr*10)+batch*17
                            rec=core.v5_inference(model,x,c,snr,cfg.train_channel,cfg,seed)
                            with torch.autocast(core.DEVICE.type,enabled=False):
                                correct=(classifier(rec.float()).argmax(1)==y).float().cpu().tolist()
                            psnr=core.psnr_each(x,rec).cpu().tolist()
                            rows.extend(dict(image_id=indices[offset+j],decoder_mode=mode,c=c,snr_db=snr,
                                repeat=repeat,psnr_db=p,correct=a) for j,(p,a) in enumerate(zip(psnr,correct)))
                            offset+=len(x)
    import pandas as pd
    return pd.DataFrame(rows)


def point_comparison(baseline,candidate,cfg):
    keys=['channel','decoder_mode','c','snr_db']
    out=frame(baseline,cfg).merge(frame(candidate,cfg),on=keys,suffixes=('_source','_candidate'),validate='one_to_one')
    out['psnr_change_db']=out.mean_image_psnr_db_candidate-out.mean_image_psnr_db_source
    out['accuracy_change_pp']=100*(out.accuracy_candidate-out.accuracy_source)
    return out


def width_selection(points,args,quality_exact):
    """Choose an adapting research subnet; do not claim all-point regression safety.

    The initial narrow slices are unadapted. Protect the trained maximum width
    exactly, require average narrow classification non-regression, and preserve
    all condition-level losses for final confirmation/action QoS certification.
    """
    narrow=points[(points.decoder_mode!='quality') & (points.c<=24)]
    control=narrow[narrow.snr_db>=15]
    psnr=float(narrow.psnr_change_db.mean())
    accuracy=float(narrow.accuracy_change_pp.mean())
    control_accuracy=float(control.accuracy_change_pp.mean())
    all_narrow=points[points.decoder_mode!='quality']
    non_regression=(accuracy>=0 and float(all_narrow.accuracy_change_pp.mean())>=0
                    and control_accuracy>=0 and float(all_narrow.psnr_change_db.min())>=-.5)
    gain=(psnr>=args.min_psnr_gain_db or
          (control_accuracy>=args.min_accuracy_gain_pp and psnr>=-.03))
    accepted=bool(quality_exact and non_regression and gain)
    return accepted,dict(research_width_selection_passed=accepted,
        narrow_psnr_gain_db=psnr,narrow_accuracy_gain_pp=accuracy,
        narrow_control_accuracy_gain_pp=control_accuracy,
        selection_rule='exact maximum-width preservation + mean narrow accuracy/control non-regression + practical gain; per-action QoS certified later')


def optimizer_for(model,args,kind,lr):
    scope=configure_trainable(model,kind)
    enc=[];other=[]
    for n,p in model.named_parameters():
        if p.requires_grad:
            (enc if n.startswith(('shared.','encoder_','latent_head.')) else other).append(p)
    groups=[]
    if enc:groups.append(dict(params=enc,lr=lr*args.encoder_lr_factor))
    if other:groups.append(dict(params=other,lr=lr))
    opt=torch.optim.AdamW(groups,weight_decay=1e-6,**({'fused':True} if core.DEVICE.type=='cuda' else {'foreach':True}))
    return opt,scope


def task_direction(reconstruction,semantic,image,ratio):
    # A controlled trade-off, not the old image-gradient non-conflict heuristic.
    # A frozen quality anchor and validation handle model-level preservation.
    r=torch.autograd.grad(reconstruction,image,retain_graph=False)[0].float()
    if semantic is None:return r,0.
    s=torch.autograd.grad(semantic,image,retain_graph=False)[0].float()
    rn=r.flatten(1).norm(dim=1);sn=s.flatten(1).norm(dim=1)
    factor=(ratio*rn/sn.clamp_min(1e-20)).clamp(max=100.)
    factor=torch.where(sn>1e-20,factor,torch.zeros_like(factor))
    added=s*factor[:,None,None,None]
    realized=(added.flatten(1).norm(dim=1)/rn.clamp_min(1e-20)).max()
    return r+added,float(realized)


def semantic_loss(classifier,rec,y,teacher_logits,clean_logits):
    with torch.autocast(rec.device.type,enabled=False):
        logits=classifier(visible_image(rec.float()))
        kd=F.kl_div(F.log_softmax(logits/2,1),F.softmax(teacher_logits/2,1),reduction='batchmean')*4
        clean=F.kl_div(F.log_softmax(logits/2,1),F.softmax(clean_logits/2,1),reduction='batchmean')*4
        student_ce=F.cross_entropy(logits,y,reduction='none')
        teacher_ce=F.cross_entropy(teacher_logits,y,reduction='none')
        preserve=F.relu(student_ce-teacher_ce-.01).mean()
        return kd+.5*preserve+.2*student_ce.mean()+.1*clean


def update(model,teacher,classifier,ema,opt,x,y,cfg,args,kind,step,per_epoch):
    model.train();teacher.eval();classifier.eval();opt.zero_grad(set_to_none=True)
    rates=training_rates(step,args.rates_per_step)
    if kind=='width':
        # Warm the new receiver paths at easier rates; all c=6..48 are trained
        # after epoch 12. Never change the evaluation/control search domain.
        epoch=step/max(1,per_epoch)
        floor=24 if epoch<2 else 12 if epoch<8 else 8 if epoch<12 else 6
        rates=list(dict.fromkeys(max(floor,c) for c in rates))
    modes=('quality',) if kind=='quality' else ('balanced','slim')
    total=sem_total=realized=0.
    for lo in range(0,len(x),cfg.batch):
        xi=paired_augmentation(x[lo:lo+cfg.batch].to(core.DEVICE,non_blocking=True),args.crop_padding)
        yi=y[lo:lo+cfg.batch].to(core.DEVICE,non_blocking=True)
        n=min(len(xi),args.semantic_images)
        snr=torch.rand(len(xi),device=xi.device)*20
        snr=torch.where(torch.rand_like(snr)<.5,torch.where(torch.rand_like(snr)<.5,15.,20.),snr)
        noise=torch.randn(len(xi),32*48,2,device=xi.device)
        h=torch.randn(len(xi),1,2,device=xi.device)/math.sqrt(2)
        pilots=torch.randn(len(xi),cfg.pilot_symbols,2,device=xi.device)
        with torch.no_grad(),torch.autocast(core.DEVICE.type,enabled=False):
            clean_logits=classifier(xi[:n].float()).detach()
        for c in rates:
            received=receiver_snr=None
            with torch.no_grad(),core.v5_amp(cfg):
                if kind=='width':
                    q=model.features(xi,snr)
                    latent=model.encode(q,c,snr)
                    received,receiver_snr,_=core.receive_with_pilots(latent,snr,cfg.train_channel,
                        cfg.pilot_symbols,noise[:,:32*c],h,pilots)
                    with teacher.budget('quality'):
                        target=teacher.decode(received,c,receiver_snr).float()
                else:
                    with teacher.budget('quality'):
                        target=teacher(xi,c,snr,cfg.train_channel,noise[:,:32*c],h,pilots).float()
            with torch.no_grad(),torch.autocast(core.DEVICE.type,enabled=False):
                target_logits=classifier(target[:n].float().clamp(0,1)).detach()
            for mode in modes:
                with model.budget(mode),core.v5_amp(cfg):
                    rec=(model.decode(received,c,receiver_snr) if kind=='width' else
                         model(xi,c,snr,cfg.train_channel,noise[:,:32*c],h,pilots)).float()
                    distortion=reconstruction_loss(rec,xi)+args.teacher_pixel_weight*F.mse_loss(rec,target)
                semantic=semantic_loss(classifier,rec[:n],yi[:n],target_logits,clean_logits)
                gradient,ratio=task_direction(distortion,semantic,rec,args.task_gradient_ratio)
                if not torch.isfinite(gradient).all():raise FloatingPointError('Nonfinite output gradient')
                fraction=len(xi)/len(x)/len(rates)/len(modes)
                rec.backward(gradient*fraction)
                total+=float(distortion.detach())*fraction
                sem_total+=float(semantic.detach())*fraction
                realized=max(realized,ratio)
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    opt.step();ema.update(model);model.decoder_mode='quality'
    return dict(reconstruction_loss=total,semantic_loss=sem_total,task_gradient_ratio_max=realized,
        gradient_norm_before_clip=float(norm),rates=rates,modes=list(modes),
        subnet_forwards=len(rates)*len(modes)*math.ceil(len(x)/cfg.batch))


def train_stage(model,classifier,data,cfg,args,kind,baseline,indices,fingerprint,stop_after_updates=None):
    folder=Path(cfg.root)/'transceiver'/kind;folder.mkdir(parents=True,exist_ok=True)
    epochs=args.quality_epochs if kind=='quality' else args.width_epochs
    lr=args.quality_lr if kind=='quality' else args.width_lr
    spec=dict(fingerprint=fingerprint,kind=kind,initial_model_digest=core.model_digest(model),epochs=epochs)
    done=folder/'complete.json';best=folder/'best.pt';last=folder/'last.pt'
    if done.exists():
        report=json.loads(done.read_text(encoding='utf-8'))
        if report['spec']!=spec:raise ValueError('Stage source/settings changed; choose a new run name')
        model.load_state_dict(core.safe_load(best)['model']);return report
    teacher=copy.deepcopy(model).eval()
    for p in teacher.parameters():p.requires_grad_(False)
    protected=protected_digest(model)
    opt,scope=optimizer_for(model,args,kind,lr)
    ema=core.EMA(model,args.ema_decay)
    initial_lrs=[g['lr'] for g in opt.param_groups]
    epoch=cursor=step=stale=0;history=[];best_score=-float('inf');total_loss=0.
    if not core.checkpoint_exists(best):
        core.atomic_save(dict(model=core.cpu_state(model),best_epoch=0,accepted=False,evidence=None),best)
    if core.checkpoint_exists(last):
        saved=core.safe_load(last)
        if saved['spec']!=spec:raise ValueError('Resume source/settings mismatch')
        model.load_state_dict(saved['model']);ema.model.load_state_dict(saved['ema']);opt.load_state_dict(saved['optimizer'])
        epoch,cursor,step,stale=[saved[k] for k in ('epoch','cursor','step','stale')]
        history,best_score,total_loss=[saved[k] for k in ('history','best_score','total_loss')]
        core.restore_rng(saved['rng'])
        print('V74_RESUME',kind,'epoch',epoch,'cursor',cursor,flush=True)
    ds=core.training_plain_data(data);per_epoch=math.ceil(len(ds)/cfg.effective_batch)
    min_epochs=min(epochs,args.minimum_quality_epochs if kind=='quality' else args.minimum_width_epochs)
    checks=args.quality_validation_every if kind=='quality' else args.width_validation_every
    modes=('quality',) if kind=='quality' else ('slim','balanced','quality')
    saved_at=time.monotonic();this_call=0;early=False
    def save():
        if kind=='width' and protected_digest(model)!=protected:
            raise RuntimeError('Protected maximum-width tensors changed during width training')
        core.atomic_save(dict(spec=spec,model=core.cpu_state(model),ema=core.cpu_state(ema.model),
            optimizer=opt.state_dict(),epoch=epoch,cursor=cursor,step=step,stale=stale,
            history=history,best_score=best_score,total_loss=total_loss,rng=core.rng_state()),last)
        print('V74_CHECKPOINT',str(last),'completed_epochs',epoch,'cursor',cursor,flush=True)
    try:
        while epoch<epochs:
            started=time.monotonic()
            for x,y in core.epoch_loader(ds,cfg,epoch,cursor):
                progress=step/max(1,per_epoch)
                warm=min(args.warmup_epochs,epochs/4)
                factor=(.2+.8*progress/max(warm,1e-6)) if progress<warm else (
                    .1+.9*.5*(1+math.cos(math.pi*min(1.,(progress-warm)/max(epochs-warm,1e-6)))))
                for group,start in zip(opt.param_groups,initial_lrs):group['lr']=start*factor
                stats=update(model,teacher,classifier,ema,opt,x,y,cfg,args,kind,step,per_epoch)
                cursor+=len(x);step+=1;this_call+=1;total_loss+=stats['reconstruction_loss']*len(x)
                if step%args.log_every==0 or cursor>=len(ds):
                    print('V74_PROGRESS',json.dumps(dict(stage=kind,epoch=epoch+1,images=cursor,
                        total_images=len(ds),**stats)),flush=True)
                if stop_after_updates is not None and this_call>=stop_after_updates:
                    save();raise InterruptedError('Deliberate resume test')
                if core.STOP_REQUESTED or time.monotonic()-saved_at>args.checkpoint_minutes*60:
                    save();saved_at=time.monotonic()
                    if core.STOP_REQUESTED:raise KeyboardInterrupt('Saved completed optimizer update')
            training_seconds=time.monotonic()-started
            validation_started=time.monotonic()
            improved=False
            if epoch==0 or (epoch+1)%checks==0 or epoch+1==epochs:
                for label,candidate in [('raw',model),('ema',ema.model)]:
                    obs=observations(candidate,classifier,data,cfg,indices,args.validation_repeats,modes)
                    accepted,evidence=paired_evidence(baseline,obs,args)
                    score=metrics(obs)['score']
                    points=point_comparison(baseline,obs,cfg)
                    if kind=='width':
                        evidence['strict_global_validation_passed']=accepted
                        quality_exact=protected_digest(candidate)==protected
                        accepted,extra=width_selection(points,args,quality_exact)
                        evidence.update(extra)
                    row=dict(epoch=epoch+1,source=label,accepted=accepted,**evidence,**metrics(obs),
                        worst_accuracy_point=points.loc[points.accuracy_change_pp.idxmin()].to_dict(),
                        protected_quality_exact=(protected_digest(candidate)==protected if kind=='width' else None))
                    history.append(row)
                    # Persist every per-condition summary, including rejected candidates.
                    points.to_csv(folder/f'points_{epoch+1:04d}_{label}.csv',index=False)
                    if accepted and score>best_score+1e-8:
                        best_score=score;improved=True
                        core.atomic_save(dict(model=core.cpu_state(candidate),best_epoch=epoch+1,
                            accepted=True,evidence=evidence,metrics=metrics(obs)),best)
                        obs.to_csv(folder/'best_validation.csv',index=False)
                    print('V74_VALIDATION',json.dumps(dict(stage=kind,**row)),flush=True)
                stale=0 if improved else stale+1
            epoch+=1;cursor=0
            print('V74_EPOCH',json.dumps(dict(stage=kind,completed_epochs=epoch,budget=epochs,
                loss=total_loss/len(ds),training_seconds=training_seconds,
                validation_seconds=time.monotonic()-validation_started,
                source_images_per_second=len(ds)/max(training_seconds,1e-9),stale_checks=stale)),flush=True)
            total_loss=0.;save();saved_at=time.monotonic()
            if core.STOP_REQUESTED:raise KeyboardInterrupt('Saved epoch')
            if epoch>=min_epochs and stale>=args.patience_checks:early=True;break
    finally:
        del opt,ema,teacher
    state=core.safe_load(best);model.load_state_dict(state['model'])
    if kind=='width' and protected_digest(model)!=protected:
        raise RuntimeError('Selected width checkpoint changed protected quality path')
    report=dict(spec=spec,scope=scope,completed_epochs=epoch,budget=epochs,best_epoch=state['best_epoch'],
        accepted=state['accepted'],evidence=state.get('evidence'),early_stopped=early,
        protected_quality_exact=(kind=='width'),validation_history=history,
        source_retained=(state['best_epoch']==0))
    write_json(report,done);return report
