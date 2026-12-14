"""Live, paired V911-compatible measurements for continuous and Sionna QAM links."""

from copy import copy
import math
from pathlib import Path
import time

import numpy as np

from lab_bank import roles_for_ids
from lab_data import digest
from v76_io import file_sha
from v80_common import channel_context
from v89_online import Ledger, seed_for
from v901_online import TimingWarmup


VARIANTS = ("continuous", "qam_app", "qam_neural")
LATENCY_SCOPE = "batch-1 GPU transceiver, including mapper/channel/demapper; excludes classifier, metric reductions and separate dummy warmup"


class RadioBackend(TimingWarmup):
    """Evaluate fresh observations without changing the existing controller API."""

    # The existing V911 round logger recognizes this exact source kind.
    kind = "fresh_online_frozen_neural_inference"

    def __init__(self, args, *, output=None):
        from v88_neural import heldout_tensors, load_frozen

        self.args = copy(args)
        self.args.output = Path(output if output is not None else args.output).resolve()
        self.core, self.model, self.classifier, self.cfg, self.hardware, provenance = load_frozen(self.args)
        # CUDA_VISIBLE_DEVICES has been applied by load_frozen before either import.
        import torch
        from v912_radio import SionnaQAM

        self.torch = torch
        self.device = self.core.DEVICE
        self.smoke = bool(getattr(args, "cpu_neural_smoke", False))
        if self.smoke:
            self.kind = "random_untrained_CPU_neural_smoke_ONLY"
        elif self.device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Research inference requires exactly one visible CUDA GPU")
        if not self.smoke and args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("The selected GPU does not support BF16")
        if self.model.receiver != "pilot_mmse":
            raise ValueError("The checkpoint must use the pilot-MMSE receiver")

        rng_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(int(getattr(args, "train_seed", 912020)))
            order = getattr(args, "quant_levels", None)
            if order is None:
                self.radio = SionnaQAM(bits_per_symbol=int(getattr(args, "qam_bits", 4)),
                                       pilot_symbols=self.model.pilot_symbols, device=self.device)
            else:
                from v913_radio import PADCCodebook
                self.radio = PADCCodebook(order, self.device, self.model.pilot_symbols)
        self.radio_config = getattr(self.radio, "radio_config",
                                    dict(bits_per_symbol=int(self.radio.bits_per_symbol),
                                         pilot_symbols=int(self.radio.pilot_symbols)))
        self.data = self.core.get_data(self.cfg)
        self.x, self.y, self.ids = heldout_tensors(self.core, self.data, self.device)
        self.roles = (
            {"guard": list(range(min(16, len(self.ids))))}
            if self.smoke else roles_for_ids(self.ids, self.cfg.seed)
        )
        self.base_provenance = provenance
        self.source_model_digest = self.core.model_digest(self.model)
        self.classifier_digest = self.core.model_digest(self.classifier)
        self.source_semantic_enabled = bool(self.model.semantic_enabled)
        self.initial_model = self.core.cpu_state(self.model)
        self.initial_radio = self.core.cpu_state(self.radio)
        self.ledger = Ledger(self.args.output)
        self.test_panel = None
        self.set_variant("continuous")

    def set_variant(self, variant, checkpoint=None, output=None):
        """Restore source weights or load one validated, independently saved artifact."""
        if variant not in VARIANTS or (variant == "continuous" and checkpoint is not None):
            raise ValueError(f"Incompatible variant and checkpoint: {variant}, {checkpoint}")
        artifact_sha = None
        recorded_model, recorded_radio = self.initial_model, self.initial_radio
        semantic_enabled = self.source_semantic_enabled
        if checkpoint is not None:
            checkpoint = Path(checkpoint).resolve()
            artifact_sha = file_sha(checkpoint)
            recorded = self.torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (recorded.get("format"), recorded.get("source_model_digest"), recorded.get("classifier_digest")) != (
                getattr(self.radio, "checkpoint_format", "BPASDC-SIONNA-v912-finetune"),
                self.source_model_digest, self.classifier_digest,
            ):
                raise ValueError("Digital checkpoint was produced from incompatible source weights")
            if recorded.get("radio_config") != self.radio_config:
                raise ValueError("Digital checkpoint constellation or pilot configuration differs")
            recorded_model, recorded_radio = recorded["model"], recorded["radio"]
            semantic_enabled = bool(recorded["semantic_enabled"])
        self.model.load_state_dict(recorded_model, strict=True)
        self.radio.load_state_dict(recorded_radio, strict=True)
        self.model.semantic_enabled = semantic_enabled
        self.model.eval().requires_grad_(False)
        self.radio.eval().requires_grad_(False)
        self.classifier.eval().requires_grad_(False)
        self.active_model_digest = self.core.model_digest(self.model)
        self.active_radio_digest = self.core.model_digest(self.radio)
        if checkpoint is not None and (
            recorded.get("model_digest"), recorded.get("radio_digest")
        ) != (self.active_model_digest, self.active_radio_digest):
            raise ValueError("The fine-tuned state differs from its recorded digest")
        self.variant, self.checkpoint, self.artifact_sha = variant, checkpoint, artifact_sha
        self.selected = digest([variant, self.active_model_digest, self.active_radio_digest,
                                self.classifier_digest, semantic_enabled, self.radio_config])
        digital_name = (f"learned Q{self.radio.order} complex codebook" if hasattr(self.radio, "order")
                        else f"{2**self.radio_config['bits_per_symbol']}-QAM")
        self.provenance = dict(
            self.base_provenance, source_model_digest=self.source_model_digest,
            classifier_digest=self.classifier_digest, active_model_digest=self.active_model_digest,
            active_radio_digest=self.active_radio_digest, active_semantic_refinement=semantic_enabled,
            radio_variant=variant, radio_config=self.radio_config if variant != "continuous" else None,
            modulation="continuous latent symbols" if variant == "continuous" else digital_name,
            fec="none", snr_definition="nominal Es/N0; N0=10^(-Es/N0[dB]/10) at unit reference symbol energy",
            noise_generator="Sionna complex_normal, seeded full-width panels shared by all links and policies",
            finetuned_checkpoint=str(checkpoint) if checkpoint is not None else None,
            finetuned_checkpoint_sha256=artifact_sha, latency_scope=LATENCY_SCOPE,
        )
        self._timing_ready = set()
        if output is not None:
            self.ledger = Ledger(output)

    def prepare_test(self, count, seed):
        """Use a fixed panel of the canonical CIFAR test split, outside BO and tuning."""
        ds = self.data["test"]
        if not 1 <= count <= len(ds):
            raise ValueError(f"Static evaluation requires 1 through {len(ds)} test images")
        indices = np.random.default_rng(seed).permutation(len(ds))[:count].tolist()
        images, labels = zip(*(ds[i] for i in indices))
        prefix = "debug_test" if self.smoke else "cifar_test"
        self.test_panel = (
            self.torch.stack(images).to(self.device), self.torch.tensor(labels, device=self.device),
            [f"{prefix}:{i}" for i in indices],
        )
        return self.test_panel[2]

    def _forward(self, x, c, snr, channel, noise, h, pn):
        with self.core.v5_amp(self.cfg):
            if self.variant == "continuous":
                return self.model(x, c, snr, channel, noise, h, pn).float(), None
            z = self.model.encode(self.model.features(x, snr), c, snr)
            with self.torch.autocast(self.device.type, enabled=False):
                received = self.radio(z.float(), snr, channel, noise, h, pn,
                                      neural=self.variant == "qam_neural", metrics=False)
            return self.model.decode(received.latent, c, received.snr_db).float(), received

    def _draws(self, n, c, seed):
        noise, h, pn = self.radio.draws(n, self.device, seed, max_c=48)
        return noise[:, :32*c].contiguous(), h, pn

    def _hardware_warmup(self, context, key):
        channel, snr = channel_context(context)
        c, mode = action_parts(key)
        steps = self.args.timing_warmups
        tag = ["v912 dummy warmup", self.variant, context, key, self.args.precision]
        seed = seed_for(tag)
        begin = time.monotonic()
        with self.torch.inference_mode(), self.model.budget(mode):
            x = self.torch.zeros(1, 3, 32, 32, device=self.device)
            noise, h, pn = self._draws(1, c, seed)
            for _ in range(steps):
                image, _ = self._forward(x, c, snr, channel, noise, h, pn)
            with self.torch.autocast(self.device.type, enabled=False):
                self.classifier(image)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize()
        self.ledger.record(dict(
            source_kind=self.kind, context=context, action=key, role="hardware_warmup",
            purpose="untimed_hardware_warmup_NOT_GP_EVIDENCE", radio_variant=self.variant,
            images=steps, model_forward_calls=steps, classifier_forward_calls=1, dummy_image=True,
            unique_source_images=0, randomness_seed=seed, randomness_key=digest(tag), logical_tag=tag,
            wall_seconds=time.monotonic() - begin, processing_ms=None, policy_input=False,
        ))

    def measure(self, context, key, role, indices, tag, meta=None):
        from v88_neural import pilot_cqi

        if role == "test" and self.test_panel is None:
            raise ValueError("Call prepare_test before selecting the test role")
        self._ensure_timing_ready(context, key)
        torch = self.torch
        channel, snr = channel_context(context)
        c, mode = action_parts(key)
        source, source_y, source_ids = self.test_panel if role == "test" else (self.x, self.y, self.ids)
        ix = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        if not len(ix):
            raise ValueError("Each measurement requires at least one image")
        x, labels = source.index_select(0, ix), source_y.index_select(0, ix)
        ids = tuple(source_ids[i] for i in indices)
        seed = seed_for(tag)
        begin = time.monotonic()
        times, psnr, correct, ber, ser, power = [], [], [], [], [], []
        singles = min(self.args.latency_samples, len(x))
        batch = self.args.batch_size
        spans = [(i, i + 1) for i in range(singles)]
        spans.extend((i, min(i + batch, len(x))) for i in range(singles, len(x), batch))
        with torch.inference_mode(), self.model.budget(mode):
            noise, h, pn = self._draws(len(x), c, seed)
            cqis = pilot_cqi(torch, h, pn, snr, channel).cpu().numpy().astype(float)
            for lo, hi in spans:
                timed = lo < singles
                if timed and self.device.type == "cuda":
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                cpu_begin = time.monotonic()
                image, received = self._forward(x[lo:hi], c, snr, channel, noise[lo:hi], h[lo:hi], pn[lo:hi])
                if timed and self.device.type == "cuda":
                    end.record()
                    end.synchronize()
                    times.append(float(start.elapsed_time(end)))
                elif timed:
                    times.append(1000 * (time.monotonic() - cpu_begin))
                psnr.append(self.core.psnr_each(x[lo:hi], image).cpu().numpy())
                with torch.autocast(self.device.type, enabled=False):
                    prediction = self.classifier(image).argmax(1)
                correct.append((prediction == labels[lo:hi]).cpu().numpy())
                if received is not None:
                    _, bit_errors, symbol_errors = self.radio.metrics(
                        received.symbol_logits, received.tx_bits, received.tx_indices, loss=False)
                    ber.append(bit_errors.cpu().numpy())
                    ser.append(symbol_errors.cpu().numpy())
                    power.append(received.transmit_power.cpu().numpy())
        values = np.column_stack((np.concatenate(psnr), np.concatenate(correct))).astype(float)
        if values.shape != (len(indices), 2) or not np.isfinite(values).all():
            raise ValueError("Invalid actual neural measurement")
        elapsed = time.monotonic() - begin
        latency = float(np.mean(times))
        sem = max(.01, float(np.std(times, ddof=1) / math.sqrt(len(times)))) if len(times) > 1 else .01
        token = digest([self.selected, context, key, role, ids, tag])
        link = {
            "ber": np.concatenate(ber).astype(float) if ber else None,
            "ser": np.concatenate(ser).astype(float) if ser else None,
            "transmit_power": np.concatenate(power).astype(float) if power else None,
        }
        if any(v is not None and (v.shape != (len(ids),) or not np.isfinite(v).all()) for v in link.values()):
            raise ValueError("Invalid QAM link metrics")
        payload = symbol_accounting(c, self.model.pilot_symbols,
                                    self.radio_config["bits_per_symbol"] if self.variant != "continuous" else None)
        detail = dict(
            source_kind=self.kind, radio_variant=self.variant, context=context, action=key, role=role,
            images=len(ids), model_forward_calls=len(spans), randomness_seed=seed, randomness_key=digest(tag),
            logical_tag=tag, token=token, wall_seconds=elapsed, processing_ms=latency,
            latency_samples=len(times), mean_psnr=float(values[:, 0].mean()), mean_accuracy=float(values[:, 1].mean()),
            **{f"mean_{name}": float(samples.mean()) if samples is not None else None
               for name, samples in link.items()},
            **payload, **(meta or {}),
        )
        self.ledger.record(detail)
        return dict(
            action=key, ids=ids, values=values, latency=latency, latency_sem=sem, token=token, cqi=cqis,
            randomness_seed=seed, randomness_key=digest(tag), neural_forward_calls=len(spans), neural_images=len(ids),
            measurement_wall_seconds=elapsed, latency_protocol=LATENCY_SCOPE, **link, **payload,
        )

    def verify_frozen(self):
        if (self.core.model_digest(self.model), self.core.model_digest(self.radio),
            self.core.model_digest(self.classifier), bool(self.model.semantic_enabled)) != (
            self.active_model_digest, self.active_radio_digest, self.classifier_digest,
            self.provenance["active_semantic_refinement"],
        ):
            raise ValueError("Active transceiver, demapper or classifier changed during evaluation")
        for name, sha in self.base_provenance.get("files", {}).items():
            if file_sha(name) != sha:
                raise ValueError(f"Original checkpoint or config changed: {name}")
        if self.checkpoint is not None and file_sha(self.checkpoint) != self.artifact_sha:
            raise ValueError("The fine-tuned checkpoint changed during evaluation")
        return dict(model_unchanged=True, training_performed=False, radio_variant=self.variant,
                    finetuned_checkpoint=self.checkpoint is not None)


def action_parts(key):
    if not key.startswith("c"):
        raise ValueError(f"Invalid action: {key}")
    channel_count, mode = key[1:].split("_", 1)
    c = int(channel_count)
    if not 6 <= c <= 48 or mode not in ("quality", "balanced", "slim"):
        raise ValueError(f"Invalid action: {key}")
    return c, mode


def symbol_accounting(c, pilots, bits_per_symbol):
    data_symbols = 32 * c
    return dict(
        nominal_rate=c / 96, data_symbols_per_image=data_symbols, pilot_symbols_per_image=pilots,
        total_symbols_per_image=data_symbols + pilots, rate_with_pilots=(data_symbols + pilots) / 3072,
        payload_bits_per_image=data_symbols * bits_per_symbol if bits_per_symbol else None,
        bits_per_symbol=bits_per_symbol,
    )
