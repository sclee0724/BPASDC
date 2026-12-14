"""Import compatible weights, train in a new run, then freeze and evaluate."""
import copy
import hashlib
import json
import re
from dataclasses import asdict, fields
from pathlib import Path
import pandas as pd
import torch
import bpasdc_v6_engine as core
from v7_io import write_json
from v7_model import RefinedSlimmableJSCC
from v7_training import panel, panel_metrics, stage_train
from v7_control import controller_studies


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def compare_frames(before, after, destination):
    keys = ['channel', 'decoder_mode', 'c', 'snr_db']
    merged = before.merge(after, on=keys, suffixes=('_source', '_v7'), validate='one_to_one')
    if merged.empty:
        return dict(available=False, reason='No shared evaluation points')
    merged['psnr_gain_db'] = merged.mean_image_psnr_db_v7 - merged.mean_image_psnr_db_source
    merged['accuracy_gain_pp'] = 100*(merged.accuracy_v7 - merged.accuracy_source)
    protocol_equal = True
    for field in ('images', 'channel_draws', 'inference_precision'):
        if field+'_source' in merged:
            protocol_equal = protocol_equal and bool((merged[field+'_source'] == merged[field+'_v7']).all())
    merged.to_csv(destination, index=False)
    quality = merged[(merged.decoder_mode == 'quality') & merged.c.isin(core.BENCH_CS)]
    focus = quality if len(quality) else merged[merged.decoder_mode == 'quality']
    return dict(available=True, matching_protocol_fields=protocol_equal, compared_points=len(focus),
        mean_psnr_gain_db=float(focus.psnr_gain_db.mean()),
        mean_accuracy_gain_pp=float(focus.accuracy_gain_pp.mean()),
        canonical_test_used_for_selection=False,
        scope='quality benchmark points; test comparison is post-selection only')


def source_paths(args):
    source = args.source_run.expanduser().resolve()
    base = args.base_run.expanduser().resolve() if args.base_run else source
    if not (base/'config.json').exists() and args.base_run is None:
        record = source/'v61_result_all.json'
        if not record.exists():
            record = source/'v61_result_control.json'
        if record.exists():
            base = Path(json.loads(record.read_text(encoding='utf-8'))['source_run'])
    if not (base/'config.json').exists():
        raise FileNotFoundError('Pass --base-run pointing to the original V6 config/classifier directory')
    candidates = [source/'transceiver/continued.pt', source/'transceiver/selected.pt']
    weight = next((p for p in candidates if core.checkpoint_exists(p)), None)
    if weight is None:
        raise FileNotFoundError('Expected transceiver/continued.pt or selected.pt in --source-run')
    return source, base, weight


def load_source(args, root):
    if args.profile == 'debug' and args.source_run is None:
        cfg, _ = core.server_config(core.server_parser().parse_args(['--profile', 'debug', '--gpu', str(args.gpu),
                                                                   '--project-root', str(root.parent)]))
        cfg.root = str(root)
        core.seed_all(cfg.seed)
        base = core.DepthAdaptiveJSCC(cfg).to(core.DEVICE).eval()
        classifier = core.Classifier(True).to(core.DEVICE).eval()
        for p in classifier.parameters():
            p.requires_grad_(False)
        return cfg, core.cpu_state(base), classifier, dict(synthetic=True, source_checkpoint=None,
            warning='Synthetic CPU integration only; no CIFAR or paper performance')
    source, base, weight = source_paths(args)
    record = json.loads((base/'config.json').read_text(encoding='utf-8'))
    if record['profile'] != args.profile:
        raise ValueError('Source profile mismatch')
    accepted = {f.name for f in fields(core.V6Config)}
    cfg = core.V6Config(**{k: v for k, v in record.items() if k in accepted})
    cfg.root = str(root)
    classifier = core.Classifier(cfg.profile == 'debug').to(core.DEVICE)
    classifier.load_state_dict(core.safe_load(base/'classifier/best.pt')['model'], strict=True)
    policy = core.safe_load(base/'classifier/evaluation_policy.pt')
    if policy['spec']['base_digest'] != core.model_digest(classifier):
        raise ValueError('Classifier weights/evaluation policy mismatch')
    micro = args.micro_batch or (256 if core.DEVICE.type == 'cuda' else 4)
    classifier = core.EvaluationClassifier(classifier, policy['chosen'], micro).to(core.DEVICE).eval()
    for p in classifier.parameters():
        p.requires_grad_(False)
    try:
        state = torch.load(weight, map_location='cpu', weights_only=True)
    except Exception:
        previous = weight.with_suffix(weight.suffix+'.prev')
        if not previous.exists():
            raise
        state = torch.load(previous, map_location='cpu', weights_only=True)
        weight = previous
    source_spec = state.get('spec', {}).get('training', {})
    for key in ('max_width', 'shared_channels', 'decoder_width', 'decoder_blocks', 'minimum_width_fraction',
                'encoder_width_exponent', 'decoder_mode_blocks', 'decoder_policy', 'receiver', 'pilot_symbols', 'train_channel'):
        if key in source_spec and json.loads(json.dumps(source_spec[key])) != json.loads(json.dumps(getattr(cfg, key))):
            raise ValueError('Source checkpoint/config architecture mismatch: '+key)
    if 'classifier' in state.get('spec', {}) and state['spec']['classifier'] != core.evaluator_signature(classifier):
        raise ValueError('Transceiver checkpoint used a different classifier')
    return cfg, state['model'], classifier, dict(synthetic=False, source_run=str(source), base_run=str(base),
        source_checkpoint=str(weight), source_checkpoint_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
        classifier=core.evaluator_signature(classifier), original_run_modified=False)


def training_recipe(args, cfg, imported):
    keys = ('receiver_epochs', 'joint_epochs', 'semantic_epochs', 'exit_epochs', 'semantic_pilot_epochs',
            'semantic_ratios', 'semantic_images', 'semantic_views', 'refine_width', 'refine_depth',
            'base_lr', 'refiner_lr', 'psnr_loss_budget', 'rates_per_step', 'validation_every', 'validation_images')
    implementation = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                      for name in ('v7_model.py', 'v7_training.py', 'v7_pipeline.py')}
    return dict(version='7.0-image-aware-refinement', implementation=implementation,
        training={k: getattr(args, k) for k in keys},
        source=imported, source_architecture=dict(max_width=cfg.max_width, decoder_width=cfg.decoder_width,
            decoder_blocks=cfg.decoder_blocks, mode_blocks=cfg.decoder_mode_blocks,
            encoder_floor=cfg.minimum_width_fraction, encoder_exponent=cfg.encoder_width_exponent),
        channel=cfg.train_channel, seed=cfg.seed, effective_batch=cfg.effective_batch, micro_batch=cfg.batch,
        validation_images=cfg.val_images, data=cfg.cifar100_path, cache=cfg.cifar_cache_root,
        train_split='original 45000 training; all original validation/test indices preserved')


def train(model, classifier, data, cfg, args, fingerprint, baseline):
    folder = Path(cfg.root)/'transceiver'
    selected = folder/'selected.pt'
    if core.checkpoint_exists(selected):
        state = core.safe_load(selected)
        if state['fingerprint'] != fingerprint:
            raise ValueError('Training recipe changed; use a new --run-name')
        model.load_state_dict(state['model'])
        return model.eval()

    def stage(name, kind, epochs, ratio, lr_factor=1.):
        if epochs < 1:
            return None
        return stage_train(model, classifier, data, cfg, args,
            dict(name=name, kind=kind, epochs=epochs, semantic_ratio=ratio,
                 base_lr=args.base_lr*lr_factor, new_lr=args.refiner_lr*lr_factor),
            baseline, fingerprint)

    stage('receiver_refinement', 'receiver', args.receiver_epochs, .15)
    initial = core.cpu_state(model)
    choices = []
    ratios = [float(v) for v in args.semantic_ratios.split(',')]
    if args.semantic_pilot_epochs:
        for index, ratio in enumerate(ratios):
            model.load_state_dict(initial)
            core.seed_all(cfg.seed+701)
            metrics = stage(f'semantic_pilot_{index}', 'joint', args.semantic_pilot_epochs, ratio)
            choices.append(dict(index=index, ratio=ratio, **metrics))
        winner = max(choices, key=lambda r: r['score'])
        checkpoint = core.safe_load(folder/f'semantic_pilot_{winner["index"]}'/'best.pt')
        model.load_state_dict(checkpoint['model'])
        ratio = winner['ratio']
    else:
        ratio = ratios[0]
    write_json(dict(candidates=choices, chosen_semantic_gradient_ratio=ratio,
                        selection_split='neural_validation_only'), folder/'semantic_pilot_selection.json')
    stage('frontier_joint', 'joint', args.joint_epochs, ratio)
    stage('semantic_polish', 'joint', args.semantic_epochs, min(1., ratio*1.25), .4)
    stage('exit_readapt', 'exits', args.exit_epochs, ratio*.5, .3)
    frame = panel(model, classifier, data, cfg, ('quality', 'balanced', 'fast'))
    core.atomic_save(dict(fingerprint=fingerprint, model=core.cpu_state(model),
                         metrics=panel_metrics(frame), digest=core.model_digest(model)), selected)
    frame.to_csv(folder/'selected_validation.csv', index=False)
    return model.eval()


@torch.inference_mode()
def final_evaluation(model, classifier, data, cfg, args):
    folder = Path(cfg.root)/'evaluation'
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    old = model.decoder_mode
    try:
        for mode in ('quality', 'balanced', 'fast'):
            model.decoder_mode = mode
            rates = core.BENCH_CS if mode == 'quality' else [12, 24, 48]
            snrs = core.SNRS if mode == 'quality' else [15., 20.]
            if cfg.profile == 'debug':
                rates, snrs = [12], [15.]
            frame = core.evaluate_grid(model, classifier, data['test'], cfg, cfg.train_channel,
                cfg.test_repeats, cfg.final_test_images, rates, snrs)
            frame['decoder_mode'] = mode
            frames.append(frame)
    finally:
        model.decoder_mode = old
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(folder/'heldout_test_grid.csv', index=False)
    q = frame[(frame.decoder_mode == 'quality') & frame.c.isin(core.BENCH_CS)]
    met = bool(len(q) == 20 and (q.psnr_gap_db >= -.3).all() and (q.accuracy_gap >= -.01).all()) if 'psnr_gap_db' in q else False
    full = cfg.profile == 'research' and cfg.final_test_images >= 10000 and cfg.test_repeats >= 3
    result = dict(images=min(len(data['test']), cfg.final_test_images), channel_repeats=cfg.test_repeats,
        measured_quality_targets_met=met, full_single_channel_protocol=full,
        exact_paper_reproduction=False, canonical_test_used_for_selection=False,
        architecture='V6 fixed-width independent-depth receiver + V7 received-feature refiner; slimmable encoder')
    write_json(result, folder/'evaluation_summary.json')
    fig, axes = core.plt.subplots(1, 2, figsize=(12, 4))
    for c, group in q.groupby('c'):
        axes[0].plot(group.snr_db, group.mean_image_psnr_db, marker='o', label=f'c={c}')
        axes[1].plot(group.snr_db, group.accuracy, marker='o', label=f'c={c}')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
        ax.set_xlabel('Nominal SNR (dB)')
    axes[0].set_ylabel('Mean per-image PSNR (dB)')
    axes[1].set_ylabel('Top-1 accuracy')
    fig.tight_layout()
    fig.savefig(folder/'heldout_test_grid.png', dpi=150)
    core.plt.close(fig)
    return result


def run(args, selection):
    selection = core.verify_torch_device(args, selection)
    name = args.run_name or f'v7_{args.profile}_h200_gpu{args.gpu}'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or '..' in name:
        raise ValueError('Run name must be a single directory name')
    root = args.project_root.expanduser().resolve()/'runs'/name
    if args.source_run:
        source = args.source_run.expanduser().resolve()
        if root == source or root.is_relative_to(source):
            raise ValueError('V7 output must be outside the original source run')
    root.mkdir(parents=True, exist_ok=True)
    cfg, weights, classifier, imported = load_source(args, root)
    if imported.get('base_run'):
        base = Path(imported['base_run']).resolve()
        if root == base or root.is_relative_to(base):
            raise ValueError('V7 output must also be outside the original V6 base run')
    cfg.batch = args.micro_batch or (256 if core.DEVICE.type == 'cuda' else 4)
    cfg.effective_batch = args.effective_batch
    cfg.workers = args.workers
    cfg.val_images = args.validation_images
    cfg.final_test_images, cfg.test_repeats = args.test_images, args.test_repeats
    cfg.cache_transceiver_gpu = core.DEVICE.type == 'cuda' and cfg.profile == 'research'
    if args.data:
        cfg.cifar100_path = str(args.data.expanduser())
    if args.cache_root:
        cfg.cifar_cache_root = str(args.cache_root.expanduser())
    if cfg.profile == 'debug':
        cfg.batch = cfg.effective_batch = 4
        cfg.workers = 0
        cfg.val_images = 8
        cfg.final_test_images = 16
        cfg.test_repeats = 1
        args.refine_width, args.refine_depth = 8, 2
        for k in ('receiver_epochs', 'joint_epochs', 'semantic_epochs', 'exit_epochs', 'semantic_pilot_epochs'):
            setattr(args, k, min(1, getattr(args, k)))
        args.semantic_ratios = '.35'
        args.semantic_images = 2
        args.semantic_views = 1
        args.validation_every = 1
        args.controller_runs, args.controller_rounds = 1, 6
        args.controller_batch = 16
        args.bo_test_audit_images = 16
        args.no_animation = True
    if core.DEVICE.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    core.seed_all(cfg.seed)
    model = RefinedSlimmableJSCC(cfg, args.refine_width, args.refine_depth).to(core.DEVICE)
    imported['weight_import'] = model.import_v6(weights)
    imported['imported_model_digest'] = core.model_digest(model)
    recipe = json.loads(json.dumps(training_recipe(args, cfg, imported)))
    fingerprint = json_hash(recipe)
    frozen = root/'training_settings.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8')) != recipe:
        raise ValueError('V7 settings/source changed; use a new --run-name')
    with core.server_run_lock(root), core.server_log(root):
        write_json(recipe, frozen)
        write_json(asdict(cfg), root/'config.json')
        write_json(imported, root/'source_import.json')
        write_json(selection, root/'environment.json')
        data = core.get_data(cfg)
        print('V7_SOURCE', json.dumps(imported), flush=True)
        print('V7_SETUP', json.dumps(dict(root=str(root), device=str(core.DEVICE), fingerprint=fingerprint,
            batch=cfg.batch, effective_batch=cfg.effective_batch, profile=cfg.profile,
            train_channel=cfg.train_channel)), flush=True)
        baseline = panel(model, classifier, data, cfg)
        baseline.to_csv(root/'import_validation.csv', index=False)
        if args.preflight_only:
            core.atomic_save(dict(model=core.cpu_state(model), fingerprint=fingerprint), root/'checkpoint_write_probe.pt')
            result = dict(preflight_only=True, root=str(root), import_validation=panel_metrics(baseline),
                          checkpoint_write_succeeded=True, synthetic=cfg.profile == 'debug')
            write_json(result, root/'preflight.json')
            return result
        if args.phase in ('all', 'train'):
            model = train(model, classifier, data, cfg, args, fingerprint, baseline)
        else:
            path = root/'transceiver/selected.pt'
            if not core.checkpoint_exists(path):
                raise FileNotFoundError('Run --phase all/train first; control/evaluate requires a V7 selected.pt')
            state = core.safe_load(path)
            if state['fingerprint'] != fingerprint:
                raise ValueError('Stored V7 model uses different settings')
            model.load_state_dict(state['model'])
        model.eval()
        frame = panel(model, classifier, data, cfg, ('quality', 'balanced', 'fast'))
        frame.to_csv(root/'selected_validation.csv', index=False)
        change = compare_frames(baseline, frame, root/'source_vs_v7_validation.csv')
        write_json(change, root/'validation_comparison.json')
        result = dict(root=str(root), version='7.0', training_completed=True,
            synthetic=cfg.profile == 'debug', exact_paper_reproduction=False,
            validation=panel_metrics(frame), import_validation=panel_metrics(baseline),
            quality_benchmark_validation_change=change,
            model_digest=core.model_digest(model))
        if args.phase in ('all', 'control'):
            result['safe_bo'] = controller_studies(model, classifier, data, cfg, args, fingerprint)
        if args.phase in ('all', 'evaluate'):
            result['evaluation'] = final_evaluation(model, classifier, data, cfg, args)
            source_grid = Path(imported['source_run'])/'evaluation/heldout_test_grid.csv' if imported.get('source_run') else None
            if source_grid is not None and source_grid.exists():
                comparison = compare_frames(pd.read_csv(source_grid),
                    pd.read_csv(root/'evaluation/heldout_test_grid.csv'), root/'evaluation/source_vs_v7_test.csv')
                write_json(comparison, root/'evaluation/test_comparison.json')
                result['source_test_comparison'] = comparison
        write_json(result, root/f'v7_result_{args.phase}.json')
        return result
