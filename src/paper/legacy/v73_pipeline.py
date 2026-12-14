"""Evidence-gated full-backbone repair, nonfatal fallback, BO, and held-out test."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import pandas as pd
import torch
import bpasdc_v6_engine as core
from v7_io import write_json
from v73_model import SlimmableReceiverJSCC, MODES, STAGE_FRACTIONS, executed_compute
from v7_pipeline import load_source
from v73_control import controller_studies
from v73_training import profiles, stage_train, make_optimizer
from v73_validation import partitions, grid, observations, metrics, paired_evidence, stable_evaluation, frame


def canonical(value):
    return json.loads(json.dumps(value))


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def saved_observations(model, classifier, data, cfg, indices, repeats, path):
    if path.exists():
        cached = pd.read_csv(path)
        keys = ['image_id', 'decoder_mode', 'c', 'snr_db', 'repeat']
        expected = len(indices) * len(grid(cfg)) * repeats * len(MODES)
        if (len(cached) != expected or cached.duplicated(keys).any()
                or set(cached.image_id) != set(indices)
                or set(cached.decoder_mode) != set(MODES)
                or set(zip(cached.c, cached.snr_db)) != set(grid(cfg))
                or set(cached['repeat']) != set(range(repeats))):
            raise ValueError('Incomplete validation cache; preserve this run and use a new run name')
        return cached
    result = observations(model, classifier, data, cfg, indices, repeats)
    atomic_csv(result, path)
    return result


def choose_pilot(records):
    valid = [r for r in records if r['accepted'] and r['best_epoch'] > 0]
    return max(valid, key=lambda r: r['best_metrics']['score']) if valid else None


def train_candidates(model, classifier, data, cfg, args, source_state, baseline, split, fingerprint):
    root = Path(cfg.root) / 'transceiver'
    root.mkdir(exist_ok=True)
    pilot_file = root / 'pilot_result.json'
    records = []
    for i, settings in enumerate(profiles(args.pilot_profiles)):
        model.load_state_dict(source_state)
        core.seed_all(cfg.seed + 720)
        stage = dict(name=f'pilot_{i}', epochs=args.pilot_epochs, pilot=True, **settings)
        result = stage_train(model, classifier, data, cfg, args, stage, baseline, split['tune'], fingerprint)
        records.append(dict(profile_index=i, profile=settings, **result))
        write_json(dict(candidates=records, canonical_test_used=False), root / 'pilot_progress.json')
    chosen = choose_pilot(records)
    pilot = dict(fingerprint=fingerprint, candidates=records, chosen=chosen,
                 slimmable_gain_on_tuning=chosen is not None, confirmation_not_yet_used=True)
    write_json(pilot, pilot_file)
    if chosen is None:
        model.load_state_dict(source_state)
        return dict(status='no_improving_pilot', chosen=None, long_training_executed=False,
                    quality_improved=False, slimmable_improved=False, source_retained=True)
    winning_path = root / f'pilot_{chosen["profile_index"]}' / 'best.pt'
    model.load_state_dict(core.safe_load(winning_path)['model'])
    pilot_digest = core.model_digest(model)
    core.atomic_save(dict(model=core.cpu_state(model), fingerprint=fingerprint,
                         digest=pilot_digest), root / 'pilot_selected.pt')
    if args.phase == 'pilot':
        return dict(status='pilot_gain_on_tuning_only', chosen=chosen['profile_index'],
                    long_training_executed=False, quality_improved=False,
                    reason='Disjoint final confirmation has not run')
    core.seed_all(cfg.seed + 721)
    settings = chosen['profile']
    stage = dict(name='validated_backbone_continue', epochs=args.main_epochs, pilot=False,
                 **dict(settings, lr=settings['lr'] * .5))
    continuation = stage_train(model, classifier, data, cfg, args, stage, baseline, split['tune'], fingerprint)
    # Choose on tuning only. A stale continuation can never displace a better pilot.
    if (continuation['accepted'] and continuation['best_metrics']['score'] > chosen['best_metrics']['score']):
        selected_path = root / stage['name'] / 'best.pt'
        selection_reason = 'continuation_won_on_tuning'
    else:
        selected_path = winning_path
        selection_reason = 'pilot_retained_on_tuning'
    model.load_state_dict(core.safe_load(selected_path)['model'])
    write_json(dict(path=str(selected_path), reason=selection_reason,
                    model_digest=core.model_digest(model), confirmation_not_yet_used=True),
               root / 'tuning_selection.json')
    return dict(status='candidate_awaiting_confirmation', chosen=chosen['profile_index'],
                long_training_executed=True, continuation=continuation,
                tuning_selected_checkpoint=str(selected_path), quality_improved=False)


def confirm_selection(model, classifier, data, cfg, args, source_state, split, fingerprint, training):
    root = Path(cfg.root) / 'transceiver'
    candidate_digest = core.model_digest(model)
    candidate = observations(model, classifier, data, cfg, split['confirm'], args.validation_repeats)
    atomic_csv(candidate, root / 'confirmation_candidate.csv')
    # One preselected trained candidate is checked against the source on a
    # disjoint cohort. Do not choose another candidate by looking at confirmation.
    model.load_state_dict(source_state)
    baseline = saved_observations(model, classifier, data, cfg, split['confirm'], args.validation_repeats,
                                 root / 'confirmation_source.csv')
    passed, evidence = paired_evidence(baseline, candidate, args)
    candidate_path = training.get('tuning_selected_checkpoint')
    if passed and candidate_path:
        model.load_state_dict(core.safe_load(Path(candidate_path))['model'])
        if core.model_digest(model) != candidate_digest:
            raise RuntimeError('Preselected candidate changed during confirmation')
    else:
        passed = False
    comparison = frame(baseline, cfg).merge(frame(candidate if passed else baseline, cfg),
        on=['channel', 'decoder_mode', 'c', 'snr_db'], suffixes=('_source', '_selected'), validate='one_to_one')
    comparison['psnr_gain_db'] = comparison.mean_image_psnr_db_selected - comparison.mean_image_psnr_db_source
    comparison['accuracy_gain_pp'] = 100 * (comparison.accuracy_selected - comparison.accuracy_source)
    atomic_csv(comparison, root / 'confirmed_selected_vs_source.csv')
    result = dict(fingerprint=fingerprint, status='confirmed_slimmable_gain' if passed else 'initial_supernet_retained',
        slimmable_improved=passed, quality_improved=bool(passed and evidence['largest_quality_gain']),
        source_retained=not passed, confirmation=evidence, training=training,
        tuning_candidate_digest=candidate_digest, selected_model_digest=core.model_digest(model),
        confirmation_rule='one tuning-selected candidate, then source fallback; no candidate search on confirmation',
        canonical_test_used_for_selection=False,
        decoder_scope='slim/balanced/quality are trained width subnets at common depth; not old depth exits',
        largest_quality_scope='compared separately to original V7 full-width quality output',
        initial_supernet_scope='narrow source slices are unadapted baselines, not original fixed-decoder quality')
    core.atomic_save(dict(model=core.cpu_state(model), fingerprint=fingerprint,
        digest=core.model_digest(model), slimmable_improved=passed,
        quality_improved=result['quality_improved']), root / 'selected.pt')
    write_json(result, root / 'selection.json')
    print('V73_SELECTION', json.dumps(result), flush=True)
    return result


def evaluate(model, classifier, data, cfg, args):
    model.eval()
    root = Path(cfg.root) / 'evaluation'
    root.mkdir(exist_ok=True)
    if (root / 'evaluation_summary.json').exists():
        record = json.loads((root / 'evaluation_summary.json').read_text(encoding='utf-8'))
        if (record['model_digest'] != core.model_digest(model) or record['requested_images'] != args.test_images
                or record['channel_repeats'] != args.test_repeats):
            raise ValueError('Test settings/selected model changed; use a new run name')
        return record
    rates, snrs = (core.BENCH_CS, core.SNRS) if cfg.profile == 'research' else ([12], [15.])
    rows = []
    with stable_evaluation():
        for mode in MODES:
            with model.budget(mode):
                one = core.evaluate_grid(model, classifier, data['test'], cfg, cfg.train_channel,
                    args.test_repeats, args.test_images, rates, snrs)
                one['decoder_mode'] = mode
                rows.append(one)
    result = pd.concat(rows, ignore_index=True)
    atomic_csv(result, root / 'heldout_test_grid.csv')
    q = result[result.decoder_mode == 'quality']
    met = bool(len(q) == 20 and (q.psnr_gap_db >= -.3).all()
               and (q.accuracy_gap >= -.01).all()) if 'psnr_gap_db' in q else False
    report = dict(model_digest=core.model_digest(model), requested_images=args.test_images,
        images=min(args.test_images, len(data['test'])), channel_repeats=args.test_repeats,
        measured_quality_targets_met=met, exact_paper_reproduction=False,
        canonical_test_used_for_selection=False, channel=cfg.train_channel, modes=list(MODES),
        architecture='slimmable encoder + stage-protected slimmable decoder; independently controlled runtime widths')
    write_json(report, root / 'evaluation_summary.json')
    fig, axes = core.plt.subplots(1, 2, figsize=(12, 4))
    for (mode, c), group in result.groupby(['decoder_mode', 'c']):
        axes[0].plot(group.snr_db, group.mean_image_psnr_db, 'o-', label=f'{mode} c={c}')
        axes[1].plot(group.snr_db, 100 * group.accuracy, 'o-', label=f'{mode} c={c}')
    for ax in axes:
        ax.set_xlabel('Nominal SNR (dB)')
        ax.legend(fontsize=6, ncol=2)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean per-image PSNR (dB)')
    axes[1].set_ylabel('Top-1 accuracy (%)')
    fig.tight_layout()
    fig.savefig(root / 'heldout_test_grid.png', dpi=150)
    core.plt.close(fig)
    return report


def preflight(model, classifier, data, cfg, args, fingerprint):
    from v73_losses import configure_trainable, update
    state, rng = core.cpu_state(model), core.rng_state()
    digest, classifier_digest = core.model_digest(model), core.model_digest(classifier)
    stage = dict(scope='joint', task_ratio=.15, lr=3e-5)
    scope = configure_trainable(model, 'joint')
    optimizer = make_optimizer(model, stage, args)
    ema = core.EMA(model, args.ema_decay)
    x, y = next(iter(core.epoch_loader(core.training_plain_data(data), cfg, 0, 0)))
    stats = update(model, ema, optimizer, x, y, classifier, cfg, args, stage, 0)
    del optimizer, ema
    model.load_state_dict(state)
    model.eval()
    core.restore_rng(rng)
    if core.model_digest(model) != digest or core.model_digest(classifier) != classifier_digest:
        raise RuntimeError('Preflight failed to preserve source/evaluator tensors')
    path = Path(cfg.root) / 'checkpoint_write_probe.pt'
    core.atomic_save(dict(fingerprint=fingerprint, probe=torch.ones(1)), path)
    assert torch.equal(core.safe_load(path)['probe'], torch.ones(1))
    report = dict(preflight_only=True, temporary_full_training_step_passed=True,
        model_and_classifier_restored=True, checkpoint_write_read_passed=True, **scope, **stats,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if core.DEVICE.type == 'cuda' else 0.)
    write_json(report, Path(cfg.root) / 'preflight.json')
    return report


def run(args, selection):
    environment = core.verify_torch_device(args, selection)
    name = args.run_name or f'v73_{args.profile}_h200_gpu{args.gpu}'
    root = args.project_root.expanduser().resolve() / 'runs' / name
    for source in (args.source_run, args.base_run):
        if source:
            source = source.expanduser().resolve()
            if root == source or root.is_relative_to(source) or source.is_relative_to(root):
                raise ValueError('Output and original source runs must be separate directories')
    root.mkdir(parents=True, exist_ok=True)
    cfg, weights, classifier, imported = load_source(args, root)
    if cfg.decoder_policy != 'fixed' or cfg.train_channel != 'awgn':
        raise ValueError('Import the original compatible AWGN V7 fixed receiver; it becomes the largest subnet')
    if cfg.profile == 'debug' and args.source_run is None:
        # The legacy 16/8/8 debug decoder collapses after width quantization.
        # Use a still-small 64/32/16 reference so all runtime width paths execute.
        cfg.decoder_width = 64
        core.seed_all(cfg.seed)
        reference = core.DepthAdaptiveJSCC(cfg).to(core.DEVICE)
        weights = core.cpu_state(reference)
        del reference
    cfg.decoder_policy = 'slimmable'
    cfg.batch, cfg.effective_batch = args.micro_batch, args.effective_batch
    cfg.workers = args.workers
    cfg.cache_transceiver_gpu = args.cache_transceiver_gpu and core.DEVICE.type == 'cuda'
    cfg.decoder_mode = 'quality'
    if args.data:
        cfg.cifar100_path = str(args.data.expanduser())
    if args.cache_root:
        cfg.cifar_cache_root = str(args.cache_root.expanduser())
    if cfg.profile == 'debug':
        cfg.batch = args.micro_batch = 2
        cfg.effective_batch = args.effective_batch = 4
        cfg.workers, args.workers = 0, 0
        args.refine_width, args.refine_depth = 24, 2
        args.pilot_epochs = args.main_epochs = args.minimum_main_epochs = 1
        args.pilot_validation_every = args.validation_every = 1
        args.semantic_images, args.validation_images, args.validation_repeats = 2, 4, 1
        args.pilot_profiles = 'decoder:0:0.00005,joint:0.15:0.00003'
        args.controller_runs, args.controller_rounds, args.controller_batch = 1, 5, 16
        args.bo_test_audit_images, args.no_animation = 0, True
        args.latency_warmups, args.latency_repeats = 0, 2
        args.test_images, args.test_repeats = 16, 1
    cfg.val_images, cfg.final_test_images, cfg.test_repeats = args.validation_images, args.test_images, args.test_repeats
    torch.backends.cudnn.benchmark = args.cudnn_benchmark and core.DEVICE.type == 'cuda'
    # Keep the frozen FP32 semantic evaluator aligned with validation. BF16
    # transceiver autocast still uses BF16 Tensor Core kernels on H200.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    core.seed_all(cfg.seed)
    model = SlimmableReceiverJSCC(cfg, args.refine_width, args.refine_depth).to(core.DEVICE)
    imported['width_transfer'] = model.import_source(weights)
    del weights
    source_state = core.cpu_state(model)
    imported['initial_model_digest'] = core.model_digest(model)
    if args.source_run and (args.source_run / 'source_import.json').exists():
        source_meta = json.loads((args.source_run / 'source_import.json').read_text(encoding='utf-8'))
        if source_meta.get('classifier', core.evaluator_signature(classifier)) != core.evaluator_signature(classifier):
            raise ValueError('V7 source and imported evaluation classifier differ')
    implementation_files = ['run_v73.py', 'v73_pipeline.py', 'v73_training.py', 'v73_losses.py',
        'v73_validation.py', 'v73_model.py', 'v73_control.py', 'bpasdc_v6_engine.py', 'v7_model.py', 'v7_pipeline.py',
        'v71_control.py', 'v7_control.py', 'v7_gp.py', 'v6_control.py', 'v5_safe_bo.py']
    keys = ['micro_batch', 'effective_batch', 'semantic_images', 'rates_per_step', 'crop_padding',
        'sandwich_modes', 'width_distill_weight', 'width_warmup_epochs',
        'pilot_profiles', 'pilot_epochs', 'main_epochs', 'minimum_main_epochs', 'validation_images',
        'validation_repeats', 'validation_every', 'pilot_validation_every', 'patience_checks',
        'warmup_epochs', 'encoder_lr_factor', 'ema_decay', 'psnr_loss_budget', 'min_psnr_gain_db',
        'min_accuracy_gain_pp', 'refine_width', 'refine_depth']
    recipe = canonical(dict(version='7.3-independent-slimmable-receiver-width', source=imported,
        source_config_sha256=(hashlib.sha256((args.base_run / 'config.json').read_bytes()).hexdigest()
                              if args.base_run else None),
        architecture=dict(max_width=cfg.max_width, decoder_width=cfg.decoder_width,
            decoder_blocks=cfg.decoder_blocks, decoder_policy=cfg.decoder_policy,
            shared_channels=cfg.shared_channels, encoder_floor=cfg.minimum_width_fraction,
            encoder_width_exponent=cfg.encoder_width_exponent, encoder_blocks=cfg.encoder_blocks,
            attention=cfg.receiver_attention, mode_blocks=cfg.decoder_mode_blocks,
            decoder_width_profiles=STAGE_FRACTIONS,
            decoder_blocks_for_all_widths=cfg.decoder_mode_blocks['quality'],
            pilot_symbols=cfg.pilot_symbols, receiver=cfg.receiver),
        training={k: getattr(args, k) for k in keys}, seed=cfg.seed, train_channel=cfg.train_channel,
        data=dict(path=cfg.cifar100_path, cache=cfg.cifar_cache_root),
        runtime=dict(torch=torch.__version__, device=str(core.DEVICE), gpu=environment.get('uuid'),
            amp=cfg.amp, channels_last=cfg.transceiver_channels_last, tf32=False,
            cudnn_benchmark=args.cudnn_benchmark, workers=cfg.workers, cpu_threads=args.cpu_threads),
        implementation={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                        for name in implementation_files}))
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    frozen = root / 'training_settings.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8')) != recipe:
        raise ValueError('Training recipe/source/runtime changed; use a new --run-name')
    with core.server_run_lock(root), core.server_log(root):
        write_json(recipe, frozen)
        write_json(asdict(cfg), root / 'config.json')
        write_json(environment, root / 'environment.json')
        write_json(imported, root / 'source_import.json')
        data = core.get_data(cfg)
        compute = [executed_compute(model, 48, mode) for mode in MODES]
        write_json(dict(profiles=compute, depth_preserved=True, independent_payload_control=True),
                   root / 'decoder_width_execution.json')
        print('V73_DECODER_WIDTHS', json.dumps(compute), flush=True)
        split = partitions(data, args.validation_images)
        write_json(split, root / 'neural_validation_partitions.json')
        print('V73_IMPORTED', json.dumps(imported), flush=True)
        if args.preflight_only:
            return preflight(model, classifier, data, cfg, args, fingerprint)
        chosen_path = root / 'transceiver' / 'selected.pt'
        chosen_record = root / 'transceiver' / 'selection.json'
        if core.checkpoint_exists(chosen_path) and chosen_record.exists():
            selected = core.safe_load(chosen_path)
            if selected['fingerprint'] != fingerprint:
                raise ValueError('Selected checkpoint recipe mismatch')
            model.load_state_dict(selected['model'])
            training = json.loads(chosen_record.read_text(encoding='utf-8'))
            if training['selected_model_digest'] != core.model_digest(model):
                raise ValueError('Selection record and checkpoint digest disagree')
        elif args.phase in ('control', 'evaluate'):
            raise FileNotFoundError('Run --phase all/train first; a selected checkpoint is required')
        else:
            baseline = saved_observations(model, classifier, data, cfg, split['tune'], args.validation_repeats,
                                         root / 'source_tuning_observations.csv')
            print('V73_BASELINE', json.dumps(dict(**metrics(baseline), points=frame(baseline, cfg).to_dict('records'))), flush=True)
            training = train_candidates(model, classifier, data, cfg, args, source_state, baseline, split, fingerprint)
            if args.phase == 'pilot':
                return dict(phase='pilot', root=str(root), **training,
                            next_command='Repeat the SAME settings with --phase all to continue')
            training = confirm_selection(model, classifier, data, cfg, args, source_state, split, fingerprint, training)
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        model.eval()
        result = dict(version='7.3', root=str(root), quality_improved=training['quality_improved'],
            slimmable_improved=training['slimmable_improved'],
            training_selection=training, exact_paper_reproduction=False,
            source_retained=training['source_retained'], gpu=environment.get('uuid'),
            execution_device=str(core.DEVICE))
        # No-gain/confirmation failure is a reported source fallback, not an
        # exception that prevents measuring BO behavior or saving final results.
        if args.phase in ('all', 'control'):
            with stable_evaluation():
                result['safe_bo'] = controller_studies(model, classifier, data, cfg, args, fingerprint)
        if args.phase in ('all', 'evaluate'):
            result['evaluation'] = evaluate(model, classifier, data, cfg, args)
        write_json(result, root / f'v73_result_{args.phase}.json')
        return result
