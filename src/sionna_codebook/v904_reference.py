"""Matched-image repeated physical reference measurements, never BO inputs."""
from pathlib import Path
import csv,math,shutil
import numpy as np
from v76_io import read,write,file_sha,fingerprint
from v80_common import immutable,csvout
from v89_online import seed_for
from lab_data import digest
from lab_bank import atomic_npz


def validate_reference_metadata(source,backend,args):
    """Preflight checks identities/budgets only; never reads response curves."""
    source=Path(source)
    for name in ('reference_status.json','reference_measurements/manifest.json','model_provenance.json','measured_reference_summary.csv','reference_draw_means.csv'):
        if not (source/name).is_file():raise FileNotFoundError('Reference source missing: '+str(source/name))
    spec=read(source/'reference_measurements/manifest.json');status=read(source/'reference_status.json');model=read(source/'model_provenance.json')
    if status['status']!='completed' or spec.get('policy_input') is not False:raise ValueError('Completed posthoc reference required')
    ids=[backend.ids[i] for i in backend.roles['confirm'][:args.round_images]]
    if spec['model_digest']!=backend.selected or spec['image_ids']!=ids:raise ValueError('Reference model/image identity differs')
    if sorted(model.get('provenance',{}).get('files',{}).values())!=sorted(backend.provenance.get('files',{}).values()):raise ValueError('Reference classifier/config differs')
    if spec['precision']!=args.precision or spec['batch_size']!=args.batch_size or spec['draws']!=args.reference_draws:raise ValueError('Reference precision/batch/draw count differs')
    contexts={f'{ch}{snr:g}' for ch in args.reference_channels for snr in args.snrs}
    if not contexts<=set(spec['contexts']) or not set(args.reference_cs)<=set(spec['cs']) or not set(args.reference_modes)<=set(spec['modes']):raise ValueError('Reference context/grid/mode coverage missing')
    if backend.kind=='fresh_online_frozen_neural_inference' and spec['source_kind']!=backend.kind:raise ValueError('Neural research requires an actual neural reference')
    return dict(model_and_images_match=True,response_values_read=False)


def import_reference(source,target,backend,args):
    """Historical actual response is copied only after fresh decisions finish."""
    source=Path(source).resolve();target=Path(target).resolve()
    if source==target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError('Reference source must be separate from the new output')
    ensure_controls_complete(target)
    validate_reference_metadata(source,backend,args)
    spec=read(source/'reference_measurements/manifest.json')
    status=read(source/'reference_status.json');model=read(source/'model_provenance.json')
    if status['status']!='completed' or spec.get('policy_input') is not False:
        raise ValueError('Completed posthoc-only measured reference required')
    if spec['model_digest']!=backend.selected:raise ValueError('Reference model differs')
    if sorted(model.get('provenance',{}).get('files',{}).values())!=sorted(backend.provenance.get('files',{}).values()):
        raise ValueError('Reference classifier/config differs')
    ids=[backend.ids[i] for i in backend.roles['confirm'][:args.round_images]]
    if spec['image_ids']!=ids or spec['precision']!=args.precision or spec['batch_size']!=args.batch_size:
        raise ValueError('Reference image cohort/precision/batch mismatch')
    if spec['draws']!=args.reference_draws:raise ValueError('Reference draw count must match declared experiment')
    contexts={f'{ch}{snr:g}' for ch in args.reference_channels for snr in args.snrs}
    if not contexts<=set(spec['contexts']) or not set(args.reference_cs)<=set(spec['cs']) or not set(args.reference_modes)<=set(spec['modes']):
        raise ValueError('Measured reference does not cover requested R/modes/contexts')
    if backend.kind=='fresh_online_frozen_neural_inference' and spec['source_kind']!=backend.kind:
        raise ValueError('A synthetic reference cannot accompany neural research')
    def selected(v):return v['context'] in contexts and v['mode'] in args.reference_modes and int(v['c']) in args.reference_cs
    def csvrows(path):
        with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    summary=[v for v in csvrows(source/'measured_reference_summary.csv') if selected(v)]
    keys={(v['context'],v['action']) for v in summary}
    if len(keys)!=len(contexts)*len(args.reference_cs)*len(args.reference_modes):raise ValueError('Missing/duplicate reference means')
    draws=[v for v in csvrows(source/'reference_draw_means.csv') if (v['context'],v['action']) in keys]
    if len(draws)!=len(keys)*args.reference_draws:raise ValueError('Missing reference draws')
    for v in summary:
        if int(v['unique_images'])!=args.round_images or int(v['fresh_channel_draws'])!=args.reference_draws or v['policy_input']!='False':
            raise ValueError('Reference n, repetitions or policy scope mismatch')
    csvout(summary,target/'measured_reference_summary.csv');csvout(draws,target/'reference_draw_means.csv')
    immutable(target/'reused_reference_provenance.json',dict(source=str(source),model_digest=backend.selected,
        source_manifest_sha256=file_sha(source/'reference_measurements/manifest.json'),
        summary_sha256=file_sha(source/'measured_reference_summary.csv'),draws_sha256=file_sha(source/'reference_draw_means.csv'),
        contexts=sorted(contexts),image_ids=ids,policy_input=False,
        imported_after_fresh_control_terminal=True,new_reference_physical_queries=0,
        scope='Previous actual measurement on identical images/model; never supplied to decide/observe'))
    write(dict(status='completed',reused_reference=True,new_cells=0,resumed_cells=0,
        expected_cells=len(keys)*args.reference_draws,summary_rows=len(summary),
        unique_images_per_R=args.round_images,draws_per_R=args.reference_draws,
        image_evaluations=0,historical_image_evaluations=len(keys)*args.reference_draws*args.round_images,
        policy_input=False,interpolation=False,monotone_fit=False),target/'reference_status.json')
    print('V904_REFERENCE_REUSED_AFTER_CONTROL',dict(source=str(source),means=len(keys),draws=len(draws),new_reference_queries=0),flush=True)
    return summary


def reference_tag(seed,context,draw):
    # Deliberately excludes R and decoder mode: common random numbers.
    return ['v902 matched reference AFTER control',int(seed),context,int(draw)]


def ensure_controls_complete(root):
    paths=sorted((Path(root)/'traces').glob('*/summary.json'))
    if not paths:raise ValueError('Terminal control traces required before reference measurements')
    plan=Path(root)/'plan.json'
    if plan.exists():
        planned={fingerprint(j)[:16] for j in read(plan)}
        if {p.parent.name for p in paths}!=planned:
            raise ValueError('All planned controls must reach terminal status before reference measurements')
    for p in paths:
        s=read(p)
        if s['status'] not in ('completed','guard_infeasible','abstained_no_eligible_action'):
            raise ValueError('Unfinished/aborted control trace: '+str(p))
    return paths


def import_controls(source,target,backend,args):
    source=Path(source).resolve();target=Path(target).resolve()
    if source==target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError('Reuse source and new output must be separate directories')
    state=read(source/'run_status.json');meta=read(source/'model_provenance.json')
    settings=read(source/'settings.json');roles=read(source/'data_roles.json')
    if state['status']!='completed':raise ValueError('Reuse source has not completed')
    if settings.get('automatic_change_detector_used') is not False:
        raise ValueError('Reuse requires V90/V90.1 known-change controls without a detector')
    if settings.get('execution')!='actual_neural_per_query' and backend.kind!='analytic_fresh_channel_fixture_NOT_NEURAL':
        raise ValueError('Synthetic/debug results cannot be imported into neural research')
    if meta['model_digest']!=backend.selected:raise ValueError('Reused control and reference model differ')
    oldfiles=meta.get('provenance',{}).get('files',{})
    newfiles=backend.provenance.get('files',{})
    if sorted(oldfiles.values())!=sorted(newfiles.values()):
        raise ValueError('Reused classifier/checkpoint/config provenance differs')
    if roles['ids']!=backend.ids:raise ValueError('Reused image identity/order differs')
    old_indices=roles['roles']['confirm'][:roles['round_images']]
    indices=backend.roles['confirm'][:args.round_images]
    if old_indices!=indices:raise ValueError('Use the exact original control image count/cohort')
    old=settings['args']
    if old['precision']!=args.precision or old['batch_size']!=args.batch_size:
        raise ValueError('Preserve original control precision and classifier batch configuration')
    expected=read(Path(__file__).parent/'reference_inputs/v90_frozen_core_sha256.json')
    for name,sha in expected.items():
        if settings.get('code',{}).get(name)!=sha:raise ValueError('Reused control core differs: '+name)
    paths=ensure_controls_complete(source)
    if state.get('accounting',{}).get('errors'):raise ValueError('Source control accounting failed')
    files={}
    for p in paths:
        for name in ('summary.json','job.json','rounds.csv','posterior_snapshots.json'):
            src=p.with_name(name)
            if not src.exists():
                if name in ('rounds.csv','posterior_snapshots.json') and read(p)['status']=='guard_infeasible':continue
                raise FileNotFoundError(src)
            rel=src.relative_to(source);dst=target/rel;sha=file_sha(src)
            if dst.exists() and file_sha(dst)!=sha:raise ValueError('Imported control changed: '+str(rel))
            if not dst.exists():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
            files[rel.as_posix()]=sha
    proof=dict(source=str(source),source_settings_sha256=file_sha(source/'settings.json'),
        source_model=meta,source_status=state,files=files,new_control_queries=0,
        reuse='Completed historical actual observations copied read-only; no replayed observation is sent to a GP',
        matched_control_image_ids=[backend.ids[i] for i in indices])
    immutable(target/'imported_control_provenance.json',proof)
    return proof


def summarize_panels(values,latencies):
    """MC uncertainty conditional on fixed images; image n is never D*n."""
    values=np.asarray(values,float)
    if values.ndim!=3 or values.shape[2]!=2 or values.shape[0]<2 or values.shape[1]<2:
        raise ValueError('Need >=2 draws and >=2 matched images with PSNR/accuracy')
    if not np.isfinite(values).all() or np.any((values[:,:,1]<0)|(values[:,:,1]>1)):
        raise ValueError('Invalid physical image statistics')
    draws,n,_=values.shape;means=values.mean(1);per_image=values.mean(0)
    mean=means.mean(0);sd=means.std(0,ddof=1);sem=sd/math.sqrt(draws)
    image_sem=per_image.std(0,ddof=1)/math.sqrt(n)
    return dict(psnr=float(mean[0]),accuracy=float(mean[1]),latency=float(np.mean(latencies)),
        psnr_draw_sd=float(sd[0]),accuracy_draw_sd=float(sd[1]),
        psnr_mc_sem=float(sem[0]),accuracy_mc_sem=float(sem[1]),
        psnr_mc_low=float(mean[0]-1.96*sem[0]),psnr_mc_high=float(mean[0]+1.96*sem[0]),
        accuracy_mc_low=float(mean[1]-1.96*sem[1]),accuracy_mc_high=float(mean[1]+1.96*sem[1]),
        psnr_draw_p05=float(np.quantile(means[:,0],.05)),psnr_draw_p95=float(np.quantile(means[:,0],.95)),
        accuracy_draw_p05=float(np.quantile(means[:,1],.05)),accuracy_draw_p95=float(np.quantile(means[:,1],.95)),
        psnr_image_sem=float(image_sem[0]),accuracy_image_sem=float(image_sem[1]),
        unique_images=n,fresh_channel_draws=draws,image_evaluations=n*draws,
        mc_interval_scope='Approximate normal MC interval conditional on these fixed images, not population certification')


def measure_reference(backend,args,stop=lambda:False):
    paths=ensure_controls_complete(args.output)
    indices=list(backend.roles['confirm'][:args.round_images])
    ids=[backend.ids[i] for i in indices]
    if len(indices)!=args.round_images:raise ValueError('Reference must match every control image')
    cs=args.reference_cs
    contexts=[f'{ch}{snr:g}' for snr in args.snrs for ch in args.reference_channels]
    spec=dict(version='902-actual-matched-reference',model_digest=backend.selected,
        source_kind=backend.kind,contexts=contexts,cs=cs,modes=args.reference_modes,
        draws=args.reference_draws,seed=args.reference_seed,image_ids=ids,indices=indices,
        image_role='confirm: identical fixed images and order as each original BO round',
        precision=args.precision,batch_size=args.batch_size,policy_input=False,
        common_randomness='Same full-width noise/h/pilots for all R/modes at fixed context/draw; independent across draws',
        control_completed_before_measurement=True,control_summary_hashes={p.parent.name:file_sha(p) for p in paths},
        interpolation=False,monotone_fit=False,reference_is_not_an_analytic_true_function=True)
    immutable(args.output/'reference_measurements/manifest.json',spec)
    cells={};draw_records=[];new=0;reused=0
    total=len(contexts)*len(cs)*len(args.reference_modes)*args.reference_draws
    print('V902_REFERENCE_PLAN',dict(cells=total,images_per_cell=len(ids),image_evaluations=total*len(ids),new_training=False),flush=True)
    for ctx in contexts:
        arms=[f'c{c}_{mode}' for c in cs for mode in args.reference_modes]
        # Rotate action order across draws to avoid always timing the same R first.
        for draw in range(args.reference_draws):
            order=np.random.default_rng(seed_for(['v902 reference order',ctx,draw,args.reference_seed])).permutation(arms)
            tag=reference_tag(args.reference_seed,ctx,draw)
            for key in order:
                if stop():raise KeyboardInterrupt('Reference stopped; rerun identical command to resume completed cells')
                root=args.output/'reference_measurements'/ctx/key
                path=root/f'draw_{draw:03d}.npz';meta=path.with_suffix('.json')
                if meta.exists():
                    record=read(meta)
                    if not path.exists() or file_sha(path)!=record['values_sha256']:raise ValueError('Completed reference cell missing/corrupt: '+str(path))
                    if record['randomness_seed']!=seed_for(tag) or record['ids_digest']!=digest(ids):raise ValueError('Reference pairing or images changed')
                    with np.load(path,allow_pickle=False) as z:values=np.asarray(z['values'],float)
                    reused+=1
                else:
                    sample=backend.measure(ctx,str(key),'reference_matched_confirm',indices,tag,
                        meta=dict(purpose='posthoc_matched_reference_ONLY',policy_input=False,reference_draw=draw,
                                  matched_draw_id=digest(tag),unique_source_images=len(ids)))
                    if tuple(sample['ids'])!=tuple(ids) or sample['randomness_seed']!=seed_for(tag):raise ValueError('Backend changed fixed reference cohort/seed')
                    values=np.asarray(sample['values'],float)
                    if values.shape!=(len(ids),2) or not np.isfinite(values).all():raise ValueError('Incomplete actual reference measurements')
                    atomic_npz(path,values=values)
                    record=dict(context=ctx,action=str(key),draw=draw,model_digest=backend.selected,source_kind=backend.kind,
                        ids_digest=digest(ids),randomness_seed=sample['randomness_seed'],randomness_key=sample['randomness_key'],
                        matched_draw_id=digest(tag),token=sample['token'],values_sha256=file_sha(path),
                        psnr=float(values[:,0].mean()),accuracy=float(values[:,1].mean()),latency=sample['latency'],
                        unique_images=len(ids),neural_images=sample['neural_images'],model_forward_calls=sample['neural_forward_calls'],
                        wall_seconds=sample['measurement_wall_seconds'],policy_input=False)
                    write(record,meta);new+=1
                if values.shape!=(len(ids),2) or not np.isfinite(values).all():raise ValueError('Stored reference image statistics changed')
                cells.setdefault((ctx,str(key)),[]).append((draw,values,record))
                draw_records.append(record)
                done=new+reused
                if done==1 or done%args.log_every==0 or done==total:
                    print('V902_REFERENCE',dict(done=done,total=total,new=new,resumed=reused,context=ctx,action=str(key),draw=draw,accuracy=record['accuracy']),flush=True)
    records=[]
    for (ctx,key),panels in sorted(cells.items()):
        panels=sorted(panels,key=lambda x:x[0]);c=int(key.split('_')[0][1:]);mode=key.split('_')[1]
        if len(panels)!=args.reference_draws:raise ValueError('Missing reference repeats')
        row=dict(context=ctx,snr=float(ctx.replace('awgn','').replace('rayleigh','')),action=key,c=c,mode=mode,r=c/96,
            **summarize_panels(np.stack([v for d,v,m in panels]),[m['latency'] for d,v,m in panels]),
            policy_input=False,source_kind=backend.kind,scope='All points actually measured on the exact control images; no interpolation or monotone fit')
        records.append(row)
    csvout(records,args.output/'measured_reference_summary.csv')
    csvout(sorted(draw_records,key=lambda r:(r['context'],r['action'],r['draw'])),args.output/'reference_draw_means.csv')
    write(dict(status='completed',new_cells=new,resumed_cells=reused,expected_cells=total,
        summary_rows=len(records),unique_images_per_R=len(ids),draws_per_R=args.reference_draws,
        image_evaluations=total*len(ids),policy_input=False,interpolation=False,monotone_fit=False),args.output/'reference_status.json')
    return records
