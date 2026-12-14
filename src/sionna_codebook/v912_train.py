"""Fine-tune the pretrained slimmable JSCC around a fixed uncoded QAM link."""

import os
from copy import copy
from pathlib import Path
from statistics import mean
import time

from v76_io import fingerprint, write


FORMAT = "BPASDC-SIONNA-v912-finetune"
MODES = ("quality", "balanced", "slim")
CHANNELS = ("awgn", "rayleigh")
ANCHORS = (10.0, 15.0, 20.0)
VAL_RATES = (8, 16, 24, 48)


def add_arguments(parser):
    parser.add_argument("--demapper-epochs", type=int, default=3)
    parser.add_argument("--joint-epochs", type=int, default=12,
                        help="Train the neural demapper and the slimmable BPASDC receiver")
    parser.add_argument("--encoder-epochs", type=int, default=0,
                        help="Optional final stage with a small learning rate on sliced encoder weights")
    parser.add_argument("--train-images", type=int, default=12000,
                        help="Images drawn from the original 45k train split per epoch (0 for all)")
    parser.add_argument("--val-images", type=int, default=192,
                        help="First images of the inherited tune role used for model selection")
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--train-seed", type=int, default=912020)
    parser.add_argument("--validate-every", type=int, default=2)


def panels(cfg, data, count):
    from torch.utils.data import ConcatDataset, Subset

    train = data["train"]
    splits = ("val", "gp_fit", "gp_cal")
    heldout = ConcatDataset([data[k] for k in splits])
    train_ids = [int(i) for i in getattr(train, "indices", range(len(train)))]
    heldout_names = [f"cifar_train:{int(i)}" for k in splits
                     for i in getattr(data[k], "indices", ())]
    if cfg.profile == "debug":
        indices = list(range(min(count, len(data["val"]))))
        selected_ids = [f"debug_val:{i}" for i in indices]
    else:
        from lab_bank import roles_for_ids
        if len(train_ids) != 45000 or len(set(train_ids)) != len(train_ids):
            raise ValueError("Expected the original 45,000 distinct BPASDC training image IDs")
        if set(train_ids).intersection(int(i.rsplit(":", 1)[1]) for i in heldout_names):
            raise ValueError("Training and held-out image IDs overlap")
        roles = roles_for_ids(heldout_names, cfg.seed)
        if count > len(roles["tune"]):
            raise ValueError("--val-images must fit the inherited 1500-image tune role")
        indices = roles["tune"][:count]
        if set(indices).intersection(roles["audit"]):
            raise ValueError("Selection and final audit images overlap")
        selected_ids = [heldout_names[i] for i in indices]
    return train, Subset(heldout, indices), dict(
        selection_role="tune" if cfg.profile != "debug" else "debug_val",
        selection_ids=selected_ids,
        training_ids_sha256=fingerprint(train_ids),
        final_audit_used_for_training_or_selection=False,
    )


def atomic_save(payload, path):
    import torch

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def capture(module):
    return {key: value.detach().to(device="cpu", copy=True) for key, value in module.state_dict().items()}


def make_optimizer(model, radio, stage):
    import torch
    from v76_model import configure

    model.requires_grad_(False)
    radio.requires_grad_(False)
    radio.receiver.requires_grad_(True)
    # AdamW's explicit single-tensor route works with the inherited sliced
    # channels-last tensors and avoids fused optimizer layout restrictions.
    groups = [dict(params=list(radio.receiver.parameters()), lr=3e-4 if stage == "demapper" else 1e-4)]
    if stage != "demapper":
        if hasattr(radio, "codebook"):
            radio.codebook.requires_grad_(True)
            groups.append(dict(params=[radio.codebook], lr=3e-5))
        configure(model, "joint" if stage == "encoder" else "decoder")
        receiver, encoder = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                group = encoder if name.startswith(("encoder_", "latent_head.")) else receiver
                group.append(parameter)
        groups.append(dict(params=receiver, lr=8e-5))
        if encoder:
            groups.append(dict(params=encoder, lr=4e-6))
    return torch.optim.AdamW(groups, weight_decay=1e-4, foreach=False, fused=False)


class NonFiniteBatch(FloatingPointError):
    pass


def train_batch(optimizer, params, compute, cfg, *, parameter_names=None, context=None):
    import torch

    optimizer.zero_grad(set_to_none=True)
    loss, *metrics = compute(cfg)
    if not torch.isfinite(loss.detach()).item():
        raise NonFiniteBatch("non-finite loss")
    loss.backward()
    try:
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True, foreach=False)
    except RuntimeError as error:
        if "for gradients from `parameters` is non-finite" not in str(error):
            raise
        active = [(i, p) for i, p in enumerate(params) if p.grad is not None]
        # An FP32 sum of squares can overflow even with finite gradients.
        # Inspect and clip those gradients before AdamW can see them.
        norms = torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float64) for _, p in active])
        finite = norms.isfinite().tolist()
        if not all(finite):
            names = parameter_names or {}
            bad = [names.get(id(p), f"parameter_{i}") for (i, p), valid in zip(active, finite) if not valid]
            raise NonFiniteBatch(f"non-finite gradient norm in {len(bad)} tensors: {', '.join(bad[:8])}") from error
        norm = torch.linalg.vector_norm(norms)
        scale = (1. / (norm + 1e-6)).clamp(max=1.)
        for _, p in active:
            p.grad.copy_(p.grad.to(torch.float64) * scale)
        print("V913_FP64_CLIP", {**(context or {}), "gradient_norm": norm.item()}, flush=True)
    optimizer.step()
    return torch.stack([value.detach() for value in (loss, *metrics)]).float()


def merge_batch_losses(pieces, n, power_weight):
    # All components are means over images. The power penalty must be applied
    # once to the full batch mean, even when forwards were split for recovery.
    if len(pieces) == 1:
        loss, mse, ce, bit, power = pieces[0][1]
    else:
        loss, mse, ce, bit, power = (
            sum(size * value for (size, _), value in zip(pieces, column)) / n
            for column in zip(*(values for _, values in pieces))
        )
    if power_weight:
        loss = loss + power_weight * (power - 1.).square()
    return loss, mse, ce, bit, power


def run_epoch(core, model, classifier, cfg, radio, dataset, args, stage, epoch, optimizer):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.data import DataLoader, Subset
    from v73_losses import training_rates, visible_image

    device = core.DEVICE
    seed = args.train_seed + 1000003 * epoch
    torch.manual_seed(seed)
    sampler_rng = torch.Generator().manual_seed(seed + 1)
    link_rng = torch.Generator(device=device).manual_seed(seed + 2)
    n = min(len(dataset), args.train_images or len(dataset))
    order = torch.randperm(len(dataset), generator=sampler_rng)[:n].tolist()
    batches = DataLoader(Subset(dataset, order), batch_size=args.train_batch_size,
                         generator=sampler_rng, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    model.train(stage != "demapper")
    radio.train()
    classifier.eval()
    task = getattr(classifier, "base", classifier)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    parameter_names = {id(p): f"{label}.{name}"
                       for label, module in (("model", model), ("radio", radio))
                       for name, p in module.named_parameters() if p.requires_grad}
    total = torch.zeros(5, dtype=torch.float32, device=device)
    anchors = torch.tensor(ANCHORS, device=device)
    samples = fp32_retries = native_retries = native_recoveries = skipped_images = skipped_batches = 0
    use_amp = device.type == "cuda" and cfg.amp
    fp32_cfg = copy(cfg)
    fp32_cfg.amp = False
    q = getattr(radio, "order", None)
    power_weight = .10 if stage == "encoder" or hasattr(radio, "codebook") else 0.
    for batch_index, (x, y) in enumerate(batches):
        if args.stop_requested():
            raise KeyboardInterrupt("Fine-tuning stopped before the next training batch")
        step = (epoch - 1) * len(batches) + batch_index
        c = training_rates(step // (len(MODES) * len(CHANNELS)), 1)[0]
        mode = MODES[(step // len(CHANNELS)) % len(MODES)]
        channel = CHANNELS[step % len(CHANNELS)]
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        n_batch = len(x)
        anchored = anchors[torch.randint(len(ANCHORS), (n_batch,), device=device, generator=link_rng)]
        blend = torch.rand((2, n_batch), device=device, generator=link_rng)
        snr = torch.where(blend[0] < .65, anchored, 10. + 10. * blend[1])
        draws = core.radio_draws(n_batch, c, device, seed + 17 + batch_index, model.pilot_symbols)

        def components(precision_cfg, x, y, snr, draws):
            with model.budget(mode):
                with core.v5_amp(precision_cfg):
                    latent = model.encode(model.features(x, snr), c, snr)
                link = radio(latent, snr, channel, *draws, neural=True, metrics=True)
                with core.v5_amp(precision_cfg):
                    image = visible_image(model.decode(link.latent, c, link.snr_db).float())
                    # Selection still uses the full original frozen evaluator.
                    logits = task(image).float()
                    with torch.no_grad():
                        target_logits = task(x).float()
            mae = F.l1_loss(image, x)
            mse = F.mse_loss(image, x)
            ce = F.cross_entropy(logits, y)
            kl = 4 * F.kl_div(F.log_softmax(logits / 2, 1),
                              F.softmax(target_logits / 2, 1), reduction="batchmean")
            power = link.transmit_power.float().mean()
            loss = .7 * mae + 3. * mse + .05 * ce + .02 * kl + .06 * link.bit_loss
            return loss, mse, ce, link.bit_loss, power

        def compute(precision_cfg, chunk_size=n_batch):
            if chunk_size == n_batch:
                pieces = [(n_batch, components(precision_cfg, x, y, snr, draws))]
            else:
                slices = (slice(start, min(start + chunk_size, n_batch)) for start in range(0, n_batch, chunk_size))
                pieces = [(part.stop - part.start,
                           components(precision_cfg, x[part], y[part], snr[part], tuple(draw[part] for draw in draws)))
                          for part in slices]
            return merge_batch_losses(pieces, n_batch, power_weight)

        context = dict(q=q, stage=stage, epoch=epoch, batch=batch_index + 1,
                       c=c, mode=mode, channel=channel)
        try:
            metrics = train_batch(optimizer, params, compute, cfg, parameter_names=parameter_names, context=context)
        except NonFiniteBatch as error:
            context["reason"] = str(error)
        else:
            total.add_(metrics, alpha=n_batch)
            samples += n_batch
            continue

        if use_amp:
            fp32_retries += 1
            print("V913_FP32_RETRY", context, flush=True)
            try:
                metrics = train_batch(optimizer, params, compute, fp32_cfg,
                                      parameter_names=parameter_names, context=context)
            except NonFiniteBatch as error:
                context["fp32_reason"] = str(error)
            else:
                total.add_(metrics, alpha=n_batch)
                samples += n_batch
                continue

        if device.type == "cuda":
            native_retries += 1
            chunk = min(8, max(1, n_batch // 2))
            print("V913_NATIVE_RETRY", {**context, "max_images_per_forward": chunk}, flush=True)
            try:
                with torch.backends.cudnn.flags(enabled=False), sdpa_kernel(SDPBackend.MATH):
                    metrics = train_batch(optimizer, params, lambda cfg: compute(cfg, chunk), fp32_cfg,
                                          parameter_names=parameter_names, context=context)
            except NonFiniteBatch as error:
                context["native_reason"] = str(error)
            else:
                native_recoveries += 1
                total.add_(metrics, alpha=n_batch)
                samples += n_batch
                print("V913_NATIVE_RECOVERED", context, flush=True)
                continue

        # Let one isolated bad batch pass. Repeated failures leave the last
        # complete epoch checkpoint available for investigation.
        optimizer.zero_grad(set_to_none=True)
        if skipped_batches or len(batches) == 1:
            raise NonFiniteBatch(f"Training could not safely complete the epoch: {context}")
        skipped_batches += 1
        skipped_images += n_batch
        print("V913_BATCH_SKIPPED", context, flush=True)
    values = (total / samples).cpu().tolist()
    return dict(zip(("loss", "mse", "classification_ce", "bit_bce", "actual_transmit_power"), values),
                images=samples, batches=len(batches) - skipped_batches,
                fp32_retries=fp32_retries, native_retries=native_retries, native_recoveries=native_recoveries,
                skipped_batches=skipped_batches, skipped_images=skipped_images)


def validate(core, model, classifier, cfg, radio, validation, args, link_kind):
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    radio.eval()
    classifier.eval()
    device = core.DEVICE
    batches = [(x.to(device), y.to(device)) for x, y in
               DataLoader(validation, batch_size=min(args.train_batch_size, cfg.batch), shuffle=False)]
    rows = []
    with torch.inference_mode():
        rates = (16, 48) if cfg.profile == "debug" else VAL_RATES
        for context_index, (channel, snr) in enumerate((ch, s) for ch in CHANNELS for s in ANCHORS):
            for mode in MODES:
                for c in rates:
                    if args.stop_requested():
                        raise KeyboardInterrupt("Fine-tuning stopped during model-selection measurement")
                    sums = torch.zeros(5, device=device)
                    with model.budget(mode):
                        for i, (x, y) in enumerate(batches):
                            seed = args.train_seed + 600000017 + context_index * 100003 + i
                            draws = core.radio_draws(len(x), c, device, seed, model.pilot_symbols)
                            if link_kind == "analog":
                                with core.v5_amp(cfg):
                                    image = model(x, c, snr, channel, *draws).float()
                            else:
                                with core.v5_amp(cfg):
                                    latent = model.encode(model.features(x, snr), c, snr)
                                result = radio(latent, snr, channel, *draws, neural=True, metrics=True)
                                with core.v5_amp(cfg):
                                    image = model.decode(result.latent, c, result.snr_db).float()
                                sums[2] += result.bit_error_rate.float().sum()
                                sums[3] += result.symbol_error_rate.float().sum()
                                sums[4] += result.transmit_power.float().sum()
                            sums[0] += core.psnr_each(x, image).sum()
                            with torch.autocast(device.type, enabled=False):
                                sums[1] += (classifier(image).argmax(dim=1) == y).sum()
                    psnr, acc, ber, ser, power = (sums / len(validation)).cpu().tolist()
                    rows.append(dict(channel=channel, esn0_db=snr, c=c, mode=mode, psnr=psnr, accuracy=acc,
                                     ber=ber if link_kind != "analog" else None,
                                     ser=ser if link_kind != "analog" else None,
                                     actual_transmit_power=power if link_kind != "analog" else None,
                                     images=len(validation)))
    contexts = [mean(r["psnr"] + 40. * r["accuracy"] for r in rows
                     if r["channel"] == channel and r["esn0_db"] == snr)
                for channel in CHANNELS for snr in ANCHORS]
    return dict(
        score=.7 * mean(contexts) + .3 * min(contexts), mean_psnr=mean(r["psnr"] for r in rows),
        mean_accuracy=mean(r["accuracy"] for r in rows), worst_context_utility=min(contexts),
        rows=rows, link=link_kind,
    )


def fine_tune(args, core, model, classifier, cfg, radio, data, output, *, stop=None):
    """Return and load the selected QAM weights. An incomplete epoch is replayed."""
    import torch
    from types import SimpleNamespace

    settings = ("demapper_epochs", "joint_epochs", "encoder_epochs", "train_images", "val_images",
                "train_batch_size", "train_seed", "validate_every")
    config = {key: int(getattr(args, key)) for key in settings}
    train_args = SimpleNamespace(**config, stop_requested=stop if stop is not None else lambda: False)
    stages = (
        ["demapper"] * train_args.demapper_epochs + ["receiver"] * train_args.joint_epochs
        + ["encoder"] * train_args.encoder_epochs
    )
    if (min(train_args.demapper_epochs, train_args.joint_epochs, train_args.encoder_epochs,
            train_args.train_images, train_args.train_seed) < 0 or not stages
            or min(train_args.val_images, train_args.train_batch_size, train_args.validate_every) < 1):
        raise ValueError("Use positive batch, validation and epoch budgets and nonnegative stage lengths")
    folder = Path(output) / "training"
    folder.mkdir(parents=True, exist_ok=True)
    selected = folder / "selected.pt"
    progress = folder / "progress.pt"
    source_digest = core.model_digest(model)
    classifier.eval().requires_grad_(False)
    classifier_digest = core.model_digest(classifier)
    train, validation, split = panels(cfg, data, train_args.val_images)
    if not len(train) or not len(validation):
        raise ValueError("Training and model selection each require nonempty image panels")
    radio_config = getattr(radio, "radio_config",
                           dict(bits_per_symbol=int(radio.bits_per_symbol), pilot_symbols=int(radio.pilot_symbols)))
    checkpoint_format = getattr(radio, "checkpoint_format", FORMAT)
    calibration_panel = None
    calibration_ids = []
    if hasattr(radio, "calibrate"):
        count = int(args.calibration_images)
        if count < 2:
            raise ValueError("Codebook calibration needs at least two training images")
        rng = torch.Generator().manual_seed(train_args.train_seed + 330017)
        indices = torch.randperm(len(train), generator=rng)[:count].tolist()
        source_ids = getattr(train, "indices", range(len(train)))
        calibration_ids = [int(source_ids[i]) for i in indices]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(train_args.train_seed + 330029)
            calibration_panel = torch.stack([train[i][0] for i in indices]).to(core.DEVICE)
    recipe = dict(
        **config, **split, source_model_digest=source_digest, classifier_digest=classifier_digest,
        radio_config=radio_config, stages=stages, split_seed=int(cfg.seed), profile=cfg.profile,
        precision="bf16" if cfg.amp else "fp32", train_esn0_db=[10., 20.],
        validation_esn0_db=list(ANCHORS), channels=list(CHANNELS),
        validation_rates=[16, 48] if cfg.profile == "debug" else list(VAL_RATES),
        selection="0.7 mean + 0.3 worst channel/SNR utility; utility = PSNR + 0.4 dB per accuracy percentage point",
    )
    if calibration_panel is not None:
        recipe["power_calibration_training_ids"] = calibration_ids
        recipe["quantizer_temperature"] = [.45, .09]

    def check(payload):
        if payload["format"] != checkpoint_format or payload["recipe"] != recipe:
            raise ValueError("Training source/profile/recipe changed. Use a new --output directory")

    def load_weights(payload):
        model.load_state_dict(payload["model"], strict=True)
        radio.load_state_dict(payload["radio"], strict=True)

    def selected_record(payload):
        load_weights(payload)
        if core.model_digest(model) != payload["model_digest"] or core.model_digest(radio) != payload["radio_digest"]:
            raise ValueError("Selected BPASDC or Sionna tensors do not match their saved digests")
        model.eval().requires_grad_(False)
        radio.eval().requires_grad_(False)
        summary = {k: v for k, v in payload.items() if k not in ("model", "radio")}
        write(summary, folder / "selection.json")
        return summary

    if selected.exists():
        chosen = torch.load(selected, map_location="cpu", weights_only=True)
        check(chosen)
        return selected_record(chosen)
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        check(state)
        load_weights(state)
        if state["epoch"] < len(stages):
            print("V913_RESUME_EPOCH", dict(q=getattr(radio, "order", None), completed_epoch=state["epoch"],
                  next_epoch=state["epoch"] + 1, total_epochs=len(stages)), flush=True)
    else:
        if calibration_panel is not None:
            radio.calibrate(core, model, cfg, calibration_panel)
        analog = validate(core, model, classifier, cfg, radio, validation, train_args, "analog")
        initial = validate(core, model, classifier, cfg, radio, validation, train_args, "qam")
        initial_weights = dict(model=capture(model), radio=capture(radio))
        state = dict(format=checkpoint_format, recipe=recipe, epoch=0, stage=None, optimizer=None,
                     **initial_weights, best=dict(epoch=0, stage="qam_initial", validation=initial, **initial_weights),
                     history=[], original_analog_validation=analog, initial_qam_validation=initial)
        atomic_save(state, progress)
        print("V912_QAM_BASELINE", dict(analog_psnr=analog["mean_psnr"], analog_accuracy=analog["mean_accuracy"],
              qam_psnr=initial["mean_psnr"], qam_accuracy=initial["mean_accuracy"]), flush=True)
    optimizer, active_stage = None, None
    for i in range(state["epoch"], len(stages)):
        stage, epoch = stages[i], i + 1
        if active_stage != stage:
            optimizer = make_optimizer(model, radio, stage)
            if state["stage"] == stage and state["optimizer"] is not None:
                optimizer.load_state_dict(state["optimizer"])
            active_stage = stage
        begin = time.monotonic()
        if calibration_panel is not None:
            radio.set_temperature(i / max(1, len(stages) - 1))
        record = run_epoch(core, model, classifier, cfg, radio, train, train_args, stage, epoch, optimizer)
        record.update(epoch=epoch, stage=stage, training_seconds=time.monotonic() - begin)
        if calibration_panel is not None:
            radio.calibrate(core, model, cfg, calibration_panel)
        if epoch % train_args.validate_every == 0 or epoch == len(stages) or stages[i + 1] != stage:
            report = validate(core, model, classifier, cfg, radio, validation, train_args, "qam")
            record["validation"] = {k: v for k, v in report.items() if k != "rows"}
            if report["score"] > state["best"]["validation"]["score"] + 1e-9:
                state["best"] = dict(epoch=epoch, stage=stage, validation=report,
                                     model=capture(model), radio=capture(radio))
        state["history"].append(record)
        state.update(epoch=epoch, stage=stage, model=capture(model), radio=capture(radio),
                     optimizer=optimizer.state_dict())
        atomic_save(state, progress)
        write(state["history"], folder / "history.json")
        print("V912_TRAIN_EPOCH", record, flush=True)
    best = state["best"]
    load_weights(best)
    if core.model_digest(classifier) != classifier_digest:
        raise ValueError("Frozen classifier weights or buffers changed")
    result = dict(format=checkpoint_format, recipe=recipe, source_model_digest=source_digest, classifier_digest=classifier_digest,
                  model_digest=core.model_digest(model), radio_digest=core.model_digest(radio),
                  semantic_enabled=bool(model.semantic_enabled), radio_config=radio_config,
                  selected_epoch=best["epoch"], selected_stage=best["stage"], validation=best["validation"],
                  original_analog_validation=state["original_analog_validation"],
                  initial_qam_validation=state["initial_qam_validation"], model=best["model"], radio=best["radio"])
    atomic_save(result, selected)
    return selected_record(result)
