"""Post-terminal paired inference diagnostics. Never an observation source for BO.

Raw NPZ cells are resumable diagnostic evidence, not a policy score table.
Image/class reports keep N unique images and D channel draws distinct.
"""
from pathlib import Path
import collections
import time
import numpy as np
from v76_io import read,write,fingerprint,file_sha
from v80_common import channel_context,immutable,csvout
from lab_bank import atomic_npz
from v89_online import seed_for

VARIANTS=('normal','noiseless','oracle_csi','semantic_off')


def diagnostic_tag(seed,context,cohort,draw):
    # Exclude R, mode, variant, and threshold: common random numbers.
    return ['v905 POSTHOC ONLY',int(seed),context,cohort,int(draw)]


def cohorts_for(backend,args):
    result={}
    for role in args.diagnostic_cohorts:
        ix=list(backend.roles[role])
        if role=='confirm':ix=ix[:args.round_images]
        if args.diagnostic_images_per_cohort:ix=ix[:args.diagnostic_images_per_cohort]
        if len(ix)<2:raise ValueError('Diagnostic cohort needs >=2 unique images')
        if set(ix)&set(backend.roles.get('audit',[])):raise ValueError('Audit images leaked to diagnostic panel')
        result[role]=ix
    return result


def oracle_receive(core,z,snr,channel,noise,h):
    """True-h MMSE diagnostic; includes oracle decoder SNR conditioning.

    Not a deployable receiver and not counted as a production QoS result.
    """
    import torch
    n=len(z);s=core.snr_vector(snr,n,z.device);n0=10.**(-s/10.)
    physical=h if channel=='rayleigh' else torch.tensor([1.,0.],device=z.device).reshape(1,1,2).expand(n,-1,-1)
    y=core.wireless_channel(z,s,channel,noise=noise,h=physical).flatten(1).reshape(n,-1,2)
    a,b=physical[...,0],physical[...,1];den=(a*a+b*b+n0[:,None]).clamp_min(1e-7)
    eq=torch.stack([(a*y[...,0]+b*y[...,1])/den,(a*y[...,1]-b*y[...,0])/den],-1).reshape_as(z)
    receiver_snr=(s+10*torch.log10(physical.square().sum(-1).flatten().clamp_min(1e-5))).clamp(-15.,30.)
    return eq,receiver_snr


def infer(backend,context,c,mode,indices,seed,variant='normal',capture=False,check_forward=False,draw_population=None):
    """Production encoder/pilot channel/decoder algebra, with temporary ablations.

    Microbatches obey the existing model's inference_micro. Equivalence to the
    ordinary forward is checked before diagnostic cells are accepted.
    """
    torch=backend.torch;core=backend.core;model=backend.model
    channel,snr=channel_context(context);device=core.DEVICE
    ix=torch.tensor(indices,device=device,dtype=torch.long)
    x=backend.x.index_select(0,ix);labels=backend.y.index_select(0,ix)
    n=len(x);micro=min(backend.args.batch_size,int(model.inference_micro))
    rows=collections.defaultdict(list);raws=[];latents=[];calls=0;started=time.monotonic()
    previous=model.semantic_enabled
    holder={}
    def latent_hook(module,inputs,output):holder['raw']=output.detach()
    hook=model.latent_head.register_forward_hook(latent_hook)
    max_error=0.
    try:
        with torch.inference_mode(),model.budget(mode):
            if variant=='semantic_off':model.semantic_enabled=False
            population=n if draw_population is None else int(draw_population)
            if population<n:raise ValueError('Channel draw population smaller than image panel')
            noise,h,pn=core.radio_draws(population,48,device,seed,model.pilot_symbols)
            noise,h,pn=noise[:n],h[:n],pn[:n]
            for lo in range(0,n,micro):
                hi=min(n,lo+micro);xx=x[lo:hi];yy=labels[lo:hi]
                nn=noise[lo:hi,:32*c].contiguous();hh=h[lo:hi];pp=pn[lo:hi]
                with core.v5_amp(backend.cfg):
                    z=model.encode(model.features(xx,snr),c,snr)
                    raw=holder['raw'].float().clone()
                    received,estimated_snr,estimate=core.receive_with_pilots(z,snr,channel,model.pilot_symbols,nn,hh,pp)
                    if variant=='noiseless':received=z;estimated_snr=core.snr_vector(snr,len(xx),device)
                    elif variant=='oracle_csi':received,estimated_snr=oracle_receive(core,z,snr,channel,nn,hh)
                    elif variant not in ('normal','semantic_off'):raise ValueError(variant)
                    image=model.decode(received,c,estimated_snr).float();calls+=1
                    if check_forward and variant=='normal':
                        direct=model(xx,c,snr,channel,nn,hh,pp).float();calls+=1
                        err=float((image-direct).abs().max());max_error=max(max_error,err)
                        if err>2e-5:raise ValueError(f'Diagnostic path differs from production forward: {err}')
                with torch.autocast(device.type,enabled=False):
                    logits=backend.classifier(image.float()).float()
                    truth=logits.gather(1,yy[:,None]).squeeze(1)
                    other=logits.clone();other.scatter_(1,yy[:,None],float('-inf'))
                    pred=logits.argmax(1);margin=truth-other.max(1).values
                    conf=logits.softmax(1).max(1).values
                physical=hh if channel=='rayleigh' else torch.tensor([1.,0.],device=device).reshape(1,1,2).expand(len(xx),-1,-1)
                vals=dict(prediction=pred,correct=(pred==yy).to(torch.uint8),
                    psnr=core.psnr_each(xx,image),margin=margin,confidence=conf,
                    raw_energy=raw.square().mean((1,2,3)),latent_energy=z.float().square().mean((1,2,3)),
                    last_channel_energy_share=raw[:,-1].square().sum((1,2))/raw.square().sum((1,2,3)).clamp_min(1e-12),
                    received_latent_mse=(received.float()-z.float()).square().mean((1,2,3)),
                    effective_snr=(snr+10*torch.log10(physical.square().sum(-1).flatten().clamp_min(1e-5))),
                    pilot_error=(estimate.float()-physical).square().sum((1,2)),
                    saturation_fraction=((image<=0)|(image>=1)).float().mean((1,2,3)))
                for k,v in vals.items():rows[k].append(v.detach().cpu().numpy())
                if capture:raws.append(raw.cpu().numpy());latents.append(z.float().cpu().numpy())
            execution=dict(model.last_decoder_execution)
            execution.update(encoder_width=model.width(c),decoder_widths=list(model.decoder_widths(c)),
                             semantic_active_width=model.semantic_refine.active_width(mode))
    finally:
        hook.remove();model.semantic_enabled=previous
    if device.type=='cuda':torch.cuda.synchronize()
    backend.ledger.record(dict(source_kind=backend.kind,role='posthoc_diagnostic',purpose='mechanism_probe' if capture else 'image_class_diagnostic',
        context=context,action=f'c{c}_{mode}',variant=variant,images=n,model_forward_calls=calls,
        classifier_forward_calls=(n+micro-1)//micro,wall_seconds=time.monotonic()-started,
        randomness_seed=seed,policy_input=False,uses_audit_images=False,production_forward_max_error=max_error))
    result={k:np.concatenate(v) for k,v in rows.items()}
    result.update(labels=labels.cpu().numpy(),ids=np.asarray([backend.ids[i] for i in indices]),
                  production_forward_max_error=np.asarray(max_error))
    if capture:result.update(raw=np.concatenate(raws),latent=np.concatenate(latents))
    return result,execution


def clean_panel(backend,indices):
    torch=backend.torch;device=backend.core.DEVICE;rows=[];margins=[]
    with torch.inference_mode(),torch.autocast(device.type,enabled=False):
        for lo in range(0,len(indices),backend.args.batch_size):
            ix=torch.tensor(indices[lo:lo+backend.args.batch_size],device=device)
            yy=backend.y[ix];logits=backend.classifier(backend.x[ix].float()).float()
            rows.extend(logits.argmax(1).cpu().tolist())
            truth=logits.gather(1,yy[:,None]).squeeze(1);other=logits.clone();other.scatter_(1,yy[:,None],float('-inf'))
            margins.extend((truth-other.max(1).values).cpu().tolist())
    backend.ledger.record(dict(source_kind=backend.kind,role='posthoc_diagnostic',purpose='clean_classifier_baseline',images=len(indices),
        model_forward_calls=0,classifier_forward_calls=(len(indices)+backend.args.batch_size-1)//backend.args.batch_size,policy_input=False,uses_audit_images=False))
    labels=backend.y[indices].cpu().numpy()
    return dict(ids=np.asarray([backend.ids[i] for i in indices]),labels=labels,
                prediction=np.asarray(rows),correct=(np.asarray(rows)==labels).astype('uint8'),margin=np.asarray(margins))


def load_cell(path,spec,expected_ids,expected_labels,seed,cell_key=None):
    with np.load(path,allow_pickle=False) as d:out={k:d[k] for k in d.files}
    if str(out['fingerprint'])!=spec or int(out['seed'])!=seed:raise ValueError('Diagnostic resume provenance mismatch: '+str(path))
    if cell_key is not None and ('cell_key' not in out or str(out['cell_key'])!=cell_key):raise ValueError('Diagnostic R/context/mode/draw cell identity mismatch')
    if not np.array_equal(out['ids'],expected_ids) or not np.array_equal(out['labels'],expected_labels):raise ValueError('Diagnostic image order mismatch')
    for k in ('correct','psnr','margin','prediction'):
        if out[k].shape!=expected_labels.shape or not np.isfinite(out[k]).all():raise ValueError('Incomplete diagnostic cell')
    return out


def summarize_stack(correct,psnr,labels,predictions):
    """Separate channel Monte Carlo variation from fixed-image heterogeneity."""
    correct=np.asarray(correct,float);d,n=correct.shape
    if d<2 or n<2:raise ValueError('Need repeated draws and distinct images')
    prob=correct.mean(0);draw=correct.mean(1)
    flip=(correct[1:]!=correct[:-1]).mean(0)
    return dict(accuracy=float(correct.mean()),channel_draw_sd=float(draw.std(ddof=1)),
        channel_mc_sem=float(draw.std(ddof=1)/np.sqrt(d)),
        unique_image_cluster_sem=float(prob.std(ddof=1)/np.sqrt(n)),
        unique_images=n,channel_draws=d,image_evaluations=n*d,
        mean_psnr=float(np.mean(psnr)),mean_temporal_flip_rate=float(flip.mean()),
        unstable_image_fraction=float(((prob>0)&(prob<1)).mean()),
        image_correct_probability=prob,image_flip_rate=flip,
        image_prediction_disagreement=np.array([1-np.max(np.bincount(predictions[:,i].astype(int),minlength=100))/d for i in range(n)]))


def prefix_delta(a,b):
    k=min(a.shape[1],b.shape[1]);aa=a[:,:k].reshape(len(a),-1);bb=b[:,:k].reshape(len(b),-1)
    drift=((aa-bb)**2).mean(1);relative=drift/((aa*aa).mean(1)+1e-12)
    cosine=(aa*bb).sum(1)/(np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1)+1e-12)
    return float(drift.mean()),float(relative.mean()),float(cosine.mean())


def run_diagnostics(backend,args,stop=lambda:False):
    from v904_reference import ensure_controls_complete
    ensure_controls_complete(args.output)
    if backend.kind!='fresh_online_frozen_neural_inference':
        # Analytic fixtures have no class logits, decoder, or real latent tensors.
        write(dict(status='skipped_engineering_fixture',neural_evidence=False),args.output/'image_diagnostics_status.json')
        return
    if backend.model.receiver!='pilot_mmse':raise ValueError('Mechanism diagnostics require the unchanged pilot-MMSE receiver')
    root=args.output/'image_diagnostics';groups=cohorts_for(backend,args)
    contexts=[f'{ch}{snr:g}' for snr in args.snrs for ch in ('awgn','rayleigh')]
    spec=dict(version='905',source_kind=backend.kind,model_digest=backend.selected,classifier_digest=backend.classifier_digest,
        source_files=backend.provenance.get('files',{}),precision=args.precision,batch_size=args.batch_size,
        effective_diagnostic_microbatch=min(args.batch_size,int(backend.model.inference_micro)),
        semantic_enabled=backend.model.semantic_enabled,receiver=backend.model.receiver,
        images={k:[backend.ids[i] for i in ix] for k,ix in groups.items()},contexts=contexts,
        cs=args.diagnostic_cs,modes=args.diagnostic_modes,draws=args.diagnostic_draws,seed=args.diagnostic_seed,
        probe_cs=args.probe_cs,probe_draws=args.probe_draws,probe_images=args.probe_images,
        variants=list(VARIANTS),policy_input=False,audit_images_used=False,
        uncertainty='Channel MC conditional on fixed images and unique-image variability reported separately; no D*N independent-image claim',
        physics='Independent block fading per image; constant h across a codeword; no round-global outage is introduced',
        probe_scope='Posthoc frozen-weight ablations; oracle CSI includes decoder conditioning; semantic-off is an ablation without retraining')
    immutable(root/'manifest.json',spec);sha=fingerprint(spec)
    # First cell checks manual decomposition against the original model forward.
    check=False;new=0;resumed=0
    for cohort,ix in groups.items():
        path=root/cohort/'clean.npz'
        if not path.exists():atomic_npz(path,**clean_panel(backend,ix),fingerprint=sha)
        with np.load(path,allow_pickle=False) as saved:
            if str(saved['fingerprint'])!=sha or saved['ids'].tolist()!=[backend.ids[i] for i in ix]:raise ValueError('Clean panel resume mismatch')
        labels=backend.y[ix].cpu().numpy();ids=np.asarray([backend.ids[i] for i in ix])
        for context in contexts:
            for mode in args.diagnostic_modes:
                for draw in range(args.diagnostic_draws):
                    seed=seed_for(diagnostic_tag(args.diagnostic_seed,context,cohort,draw))
                    for c in args.diagnostic_cs:
                        if stop():raise KeyboardInterrupt('Stopped during posthoc image diagnostics')
                        path=root/cohort/context/mode/f'c{c}_draw{draw:03}.npz'
                        cell_key=fingerprint([cohort,context,mode,c,draw])
                        if path.exists():load_cell(path,sha,ids,labels,seed,cell_key);resumed+=1;continue
                        values,execution=infer(backend,context,c,mode,ix,seed,check_forward=not check)
                        check=True
                        atomic_npz(path,**values,fingerprint=sha,seed=seed,cell_key=cell_key)
                        immutable(root/'execution'/f'{mode}_c{c}.json',execution)
                        new+=1
                    print('V905_IMAGE_PANEL',dict(cohort=cohort,context=context,mode=mode,draw=draw+1,total=args.diagnostic_draws),flush=True)
    # Mechanism probes use precisely the first probe_images in each cohort.
    # A group is committed atomically only after every ablation/R has finished.
    for cohort,allix in groups.items():
        ix=allix[:args.probe_images]
        for context in contexts:
            for mode in args.diagnostic_modes:
                for draw in range(args.probe_draws):
                    if stop():raise KeyboardInterrupt('Stopped during mechanism probes')
                    path=root/'mechanisms'/cohort/context/mode/f'draw{draw:03}.json'
                    if path.exists():
                        if read(path)['fingerprint']!=sha:raise ValueError('Probe resume mismatch')
                        continue
                    seed=seed_for(diagnostic_tag(args.diagnostic_seed,context,cohort,draw))
                    records=[];previous=None;deltas=[]
                    for c in args.probe_cs:
                        normal,exe=infer(backend,context,c,mode,ix,seed,capture=True,check_forward=True,draw_population=len(allix))
                        if previous is not None and c==previous[0]+1:
                            a=previous[1];rd=prefix_delta(a['raw'],normal['raw']);zd=prefix_delta(a['latent'],normal['latent'])
                            deltas.append(dict(c_from=previous[0],c_to=c,raw_prefix_mse=rd[0],raw_prefix_relative_mse=rd[1],raw_prefix_cosine=rd[2],
                                normalized_prefix_mse=zd[0],normalized_prefix_relative_mse=zd[1],normalized_prefix_cosine=zd[2],
                                encoder_width_from=previous[2]['encoder_width'],encoder_width_to=exe['encoder_width'],
                                decoder_widths_from=previous[2]['decoder_widths'],decoder_widths_to=exe['decoder_widths']))
                        for variant in VARIANTS:
                            val=normal if variant=='normal' else infer(backend,context,c,mode,ix,seed,variant,draw_population=len(allix))[0]
                            records.append(dict(c=c,variant=variant,psnr=float(val['psnr'].mean()),accuracy=float(val['correct'].mean()),
                                raw_energy=float(val['raw_energy'].mean()),last_channel_energy_share=float(val['last_channel_energy_share'].mean()),
                                received_latent_mse=float(val['received_latent_mse'].mean()),mean_margin=float(val['margin'].mean()),
                                production_forward_max_error=float(val['production_forward_max_error'])))
                        previous=(c,normal,exe)
                    write(dict(fingerprint=sha,context=context,cohort=cohort,mode=mode,draw=draw,seed=seed,unique_images=len(ix),
                        image_ids=[backend.ids[i] for i in ix],policy_input=False,records=records,prefix_deltas=deltas),path)
                    print('V905_MECHANISM_PANEL',cohort,context,mode,draw+1,flush=True)
    backend.verify_frozen()
    summarize(args.output)
    write(dict(status='completed',new_image_cells=new,resumed_image_cells=resumed,
        policy_input=False,raw_npz_in_diagnostic_zip=False,model_unchanged=True,
        cohorts={k:len(v) for k,v in groups.items()},draws=args.diagnostic_draws),args.output/'image_diagnostics_status.json')


def summarize(output):
    root=Path(output)/'image_diagnostics'
    if not (root/'manifest.json').exists():return
    spec=read(root/'manifest.json');summary=[];classes=[];images=[];paired=[];drawrows=[];confusions=[];fading=[]
    for cohort,ids in spec['images'].items():
        with np.load(root/cohort/'clean.npz',allow_pickle=False) as v:clean={k:v[k] for k in v.files}
        for context in spec['contexts']:
            for mode in spec['modes']:
                previous=None
                for c in spec['cs']:
                    paths=[root/cohort/context/mode/f'c{c}_draw{d:03}.npz' for d in range(spec['draws'])]
                    if not all(p.exists() for p in paths):continue
                    cells=[]
                    for p in paths:
                        with np.load(p,allow_pickle=False) as v:cells.append({k:v[k] for k in v.files})
                    if any(v['ids'].tolist()!=ids or not np.array_equal(v['labels'],clean['labels']) for v in cells):raise ValueError('Unpaired diagnostic cells')
                    labels=clean['labels'];correct=np.array([v['correct'] for v in cells]);psnr=np.array([v['psnr'] for v in cells]);pred=np.array([v['prediction'] for v in cells])
                    stat=summarize_stack(correct,psnr,labels,pred);meta=dict(cohort=cohort,context=context,mode=mode,c=c,r=c/96)
                    summary.append(dict(meta,**{k:v for k,v in stat.items() if not isinstance(v,np.ndarray)},
                        clean_accuracy=float(clean['correct'].mean()),clean_correct_subset_accuracy=float(correct[:,clean['correct'].astype(bool)].mean()) if clean['correct'].any() else None,
                        mean_margin=float(np.mean([v['margin'] for v in cells]))))
                    for d,v in enumerate(cells):drawrows.append(dict(meta,draw=d,accuracy=float(v['correct'].mean()),psnr=float(v['psnr'].mean()),seed=int(v['seed'])))
                    esnr=np.array([v['effective_snr'] for v in cells])
                    for low,high in zip([-100.,0.,5.,10.,15.,20.,25.],[0.,5.,10.,15.,20.,25.,100.]):
                        mask=(esnr>=low)&(esnr<high);count=int(mask.sum())
                        if count:fading.append(dict(meta,effective_snr_low=low,effective_snr_high=high,
                            image_draws=count,unique_images=int(mask.any(0).sum()),accuracy=float(correct[mask].mean()),
                            psnr=float(psnr[mask].mean()),scope='Descriptive true-h conditioning for diagnosis only; not policy telemetry'))
                    for k in range(100):
                        mask=labels==k;n=int(mask.sum())
                        if not n:continue
                        st=summarize_stack(correct[:,mask],psnr[:,mask],labels[mask],pred[:,mask]) if n>1 else None
                        classes.append(dict(meta,class_id=k,unique_images=n,channel_draws=len(cells),accuracy=float(correct[:,mask].mean()),
                            clean_accuracy=float(clean['correct'][mask].mean()),mean_margin=float(np.mean([v['margin'][mask] for v in cells])),
                            channel_mc_sem=float(correct[:,mask].mean(1).std(ddof=1)/np.sqrt(len(cells))),
                            unique_image_cluster_sem=st['unique_image_cluster_sem'] if st else None,
                            temporal_flip_rate=float((correct[1:,mask]!=correct[:-1,mask]).mean())))
                    for i,img in enumerate(ids):
                        images.append(dict(meta,image_id=img,class_id=int(labels[i]),clean_correct=int(clean['correct'][i]),clean_margin=float(clean['margin'][i]),
                            correctness_probability=float(stat['image_correct_probability'][i]),temporal_flip_rate=float(stat['image_flip_rate'][i]),
                            prediction_disagreement=float(stat['image_prediction_disagreement'][i]),mean_psnr=float(psnr[:,i].mean()),
                            mean_margin=float(np.mean([v['margin'][i] for v in cells])),
                            mean_effective_snr=float(esnr[:,i].mean()),channel_draws=len(cells)))
                    matrix=np.zeros((100,100),dtype=int)
                    for d in range(len(cells)):np.add.at(matrix,(labels,pred[d]),1)
                    for actual,guessed in zip(*np.nonzero(matrix)):
                        confusions.append(dict(meta,true_class=int(actual),predicted_class=int(guessed),count_image_draws=int(matrix[actual,guessed]),
                            unique_images_in_true_class=int((labels==actual).sum()),channel_draws=len(cells)))
                    if previous is not None and c==previous[0]+1:
                        for metric,arr,old in [('accuracy',correct.astype(float),previous[1].astype(float)),('psnr',psnr,previous[2])]:
                            delta=arr-old;perdraw=delta.mean(1);perimage=delta.mean(0)
                            dm=float(delta.mean());sem=float(perdraw.std(ddof=1)/np.sqrt(len(cells)))
                            paired.append(dict(meta,c_from=previous[0],c_to=c,metric=metric,delta=dm,conditional_mc_sem=sem,
                                unique_image_paired_sem=float(perimage.std(ddof=1)/np.sqrt(len(ids))),
                                negative_beyond_conditional_MC=dm+1.96*sem<0,
                                unique_images=len(ids),channel_draws=len(cells),scope='Exploratory adjacent contrasts; unadjusted intervals, fixed image cohort'))
                    previous=(c,correct,psnr)
    for name,data in [('summary',summary),('class_accuracy',classes),('image_accuracy',images),('paired_adjacent_deltas',paired),('channel_draw_means',drawrows),('confusion_sparse',confusions),('fading_bins',fading)]:
        csvout(data,root/(name+'.csv'))
    probes=[];prefix=[]
    for path in sorted((root/'mechanisms').glob('*/*/*/draw*.json')):
        v=read(path);base={k:v[k] for k in ('context','cohort','mode','draw','seed','unique_images')}
        probes.extend(dict(base,**r) for r in v['records']);prefix.extend(dict(base,**r) for r in v['prefix_deltas'])
    csvout(probes,root/'mechanism_ablations.csv');csvout(prefix,root/'latent_prefix_drift.csv')
    write(dict(summary_cells=len(summary),class_cells=len(classes),image_rows=len(images),adjacent_contrasts=len(paired),
        negative_conditional_MC_contrasts=sum(v['negative_beyond_conditional_MC'] for v in paired),
        interpretation='Nonmonotonicity is tested with paired draws, not smoothed away. Noiseless/oracle/semantic-off comparisons narrow hypotheses; they do not uniquely identify a cause or justify changing the trained model.',
        image_uncertainty='MC intervals condition on the fixed images. Repeated draws do not create new images. confirm/tune are development cohorts; audit images are excluded.',
        class_names='CIFAR-100 fine label IDs 0..99; class sample sizes are included'),root/'analysis_scope.json')
