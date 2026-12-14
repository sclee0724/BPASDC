"""Fine-tune the V76 source with uncoded Sionna QAM and run the V911 controller."""

import argparse
from importlib.metadata import version
from pathlib import Path
import signal
import sys
import zipfile

from device_bootstrap import server_run_lock
import run_v909
from v76_io import file_sha, write
from v80_common import immutable
from v911_cases import PROFILES_BY_SNR


LINK_LABELS = {
    "continuous": "V76 continuous JSCC",
    "qam_app": "Fine-tuned uncoded {order}-QAM / APP",
    "qam_neural": "Fine-tuned uncoded {order}-QAM / neural demapper",
}


def parser(*, padc=False):
    # The shared runner supplies exactly the hardware and input options used by V911.
    base = run_v909.parser()
    p = argparse.ArgumentParser(description=__doc__)
    for action in base._actions:
        if action.dest in {
            "gpu", "expected_gpu", "source_run", "base_run", "data", "cache_root", "output",
            "runs", "round_images", "batch_size", "precision", "cpu_threads", "pre_rounds",
            "post_rounds", "timing_warmups", "latency_samples", "log_every", "seed", "cpu_neural_smoke",
        }:
            p._add_action(action)
    p.set_defaults(gpu="0", output=Path(__file__).resolve().parent / "runs/v912_sionna_gpu0", seed=910020)
    p.add_argument("--stage", choices=["all", "preflight", "train", "evaluate", "control"], default="all")
    p.add_argument("--snrs", default="10,15,20", help="Distinct nominal Es/N0 values from 1 to 20 dB for static evaluation")
    if not padc:
        p.add_argument("--qam-bits", type=int, choices=(4, 6), default=4)
    p.add_argument("--eval-images", type=int, default=1000)
    p.add_argument("--eval-draws", type=int, default=3)
    p.add_argument("--eval-cs", default="6,12,16,20,24,32,48")
    p.add_argument("--eval-modes", default="quality,balanced,slim")
    p.add_argument("--control-variants", default="qam_neural",
                   help="Comma-separated subset of qam_neural,qam_app,continuous")
    from v912_train import add_arguments
    add_arguments(p)
    return p


def normalize(args):
    for name in ("source_run", "base_run", "data", "cache_root", "output"):
        value = getattr(args, name).expanduser().resolve()
        setattr(args, name, value)
    args.snrs = [float(snr) for snr in args.snrs.split(",")]
    if not args.snrs or len(set(args.snrs)) != len(args.snrs) or any(not 1 <= s <= 20 for s in args.snrs):
        raise ValueError("Use distinct static evaluation Es/N0 values from 1 to 20 dB")
    args.control_variants = args.control_variants.split(",")
    if (not args.control_variants or set(args.control_variants) - LINK_LABELS.keys()
            or len(set(args.control_variants)) != len(args.control_variants)):
        raise ValueError("Invalid or duplicate controller link variants")
    if min(args.batch_size, args.runs, args.cpu_threads, args.pre_rounds, args.post_rounds,
           args.eval_images, args.eval_draws, args.timing_warmups, args.latency_samples) < 1:
        raise ValueError("Execution budgets must be positive")
    args.profile = "debug" if args.cpu_neural_smoke else "research"
    if args.cpu_neural_smoke and args.stage != "preflight":
        raise ValueError("Random CPU smoke weights are limited to preflight")
    if not args.cpu_neural_smoke and not args.data.exists():
        raise FileNotFoundError(f"Local CIFAR-100 archive or directory required: {args.data}")
    for source in (args.source_run, args.base_run):
        if args.output.is_relative_to(source) or source.is_relative_to(args.output):
            raise ValueError("Output must be separate from the original transceiver and classifier runs")


def phase_backend(args, output):
    from v912_backend import RadioBackend
    return RadioBackend(argparse.Namespace(**{**vars(args), "output": output}))


def preflight(args):
    import numpy as np
    backend = phase_backend(args, args.output / "preflight")
    rows = []
    for variant in ("continuous", "qam_app", "qam_neural"):
        backend.set_variant(variant)
        for context, action in (("awgn10", "c6_slim"), ("rayleigh15", "c16_balanced"),
                                ("awgn20", "c48_quality"), ("rayleigh20", "c48_quality")):
            sample = backend.measure(context, action, "preflight", backend.roles["guard"][:16],
                                     ["v912-preflight", args.seed, context, action])
            if not np.isfinite(sample["values"]).all():
                raise ValueError(f"Invalid {variant} reconstruction at {context}/{action}")
            if variant != "continuous":
                ber = np.asarray(sample["ber"])
                if not np.isfinite(ber).all() or np.any((ber < 0) | (ber > 1)):
                    raise ValueError(f"Invalid uncoded BER at {context}/{action}")
            rows.append({"variant": variant, "context": context, "action": action,
                         "psnr_db": float(sample["values"][:, 0].mean()),
                         "accuracy": float(sample["values"][:, 1].mean())})
        backend.verify_frozen()
    info = {
        "status": "passed", "profile": args.profile, "hardware": backend.hardware,
        "sionna_no_rt": version("sionna-no-rt"), "torch": backend.torch.__version__,
        "qam_bits": args.qam_bits, "trained_source": not args.cpu_neural_smoke, "checks": rows,
    }
    write(info, args.output / "preflight" / "status.json")
    print("V912_PREFLIGHT_PASSED", info["hardware"], "Sionna", info["sionna_no_rt"], flush=True)


def train(args):
    from v912_train import fine_tune
    backend = phase_backend(args, args.output / "training")
    result = fine_tune(args, backend.core, backend.model, backend.classifier, backend.cfg,
                       backend.radio, backend.data, args.output, stop=lambda: run_v909.STOP)
    validation = result["validation"]
    print("V912_TRAINING_COMPLETE", dict(epoch=result["selected_epoch"], stage=result["selected_stage"],
                                         psnr=validation["mean_psnr"], accuracy=validation["mean_accuracy"],
                                         model_digest=result["model_digest"], radio_digest=result["radio_digest"]),
          flush=True)


def evaluate(args, checkpoint):
    from v912_evaluate import evaluate_static
    output = args.output / "evaluation"
    backend = phase_backend(args, output)
    evaluate_static(backend, args, output, checkpoint, stop=lambda: run_v909.STOP)


def control(args, checkpoint, *, codebook_order=None):
    from v912_backend import RadioBackend
    profiles = sorted({p for options in PROFILES_BY_SNR.values() for p in options})
    options = (
        "gpu", "expected_gpu", "source_run", "base_run", "data", "cache_root", "runs", "round_images",
        "batch_size", "precision", "cpu_threads", "pre_rounds", "post_rounds", "timing_warmups",
        "latency_samples", "log_every", "seed",
    )
    common = [part for key in options for part in ("--" + key.replace("_", "-"), str(getattr(args, key)))]
    for variant in args.control_variants:
        if run_v909.STOP:
            raise KeyboardInterrupt("Stopped before the next controller link")
        tuned = checkpoint if variant != "continuous" else None
        bits = codebook_order.bit_length() - 1 if codebook_order else args.qam_bits
        label = LINK_LABELS[variant].format(order=2**bits)
        if codebook_order and tuned:
            decoder = "neural LLR" if variant == "qam_neural" else "APP"
            label = f"Learned Q{codebook_order} codebook / {decoder}"
        parameters = dict(variant=variant, label=label, constellation_levels=2**bits if tuned else None,
                          bits_per_symbol=bits if tuned else None, ldpc=False,
                          checkpoint_sha256=file_sha(tuned) if tuned else None,
                          snr_definition="nominal Es/N0 per complex reference symbol")

        def factory(config):
            config.qam_bits = bits
            config.quant_levels = codebook_order
            config.train_seed = args.train_seed
            backend = RadioBackend(config)
            backend.set_variant(variant, checkpoint=tuned)
            return backend

        output = args.output / "control" / variant
        flags = [*common, "--output", str(output), "--snrs", "10,15,20",
                 "--psnr-thresholds", "31,34,35", "--acc-thresholds", "75,77,79",
                 "--profiles", ",".join(profiles), "--scenarios", "awgn_to_rayleigh",
                 "--finishers", "local24", "--operating-psnr-betas", "3.2",
                 "--operating-acc-betas", "2.8", "--reference-grid", "none"]
        from v911_plot import render
        result = run_v909.main(flags, version="91.3" if codebook_order else "91.2", extra_report=render,
                               profiles_by_snr=PROFILES_BY_SNR, neural_factory=factory, link=parameters)
        if result == 130:
            raise KeyboardInterrupt("Controller interrupted")
        if result:
            raise RuntimeError(f"Controller failed for {variant}: {result}")


def package_diagnostics(root, filename="v912_diagnostics.zip"):
    target = root / filename
    temporary = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as out:
        for path in sorted(root.rglob("*")):
            if (path.is_file() and path.suffix not in {".pt", ".pth", ".zip", ".tmp", ".npz", ".pyc"}
                    and path.name != ".run.lock"):
                out.write(path, path.relative_to(root))
    temporary.replace(target)
    return target


def main(argv=None):
    args = parser().parse_args(argv)
    normalize(args)
    root = args.output
    status_path = root / ("preflight_run_status.json" if args.stage == "preflight" else "v912_run_status.json")
    with server_run_lock(root):
        stages = ("train", "evaluate", "control") if args.stage == "all" else (args.stage,)
        checkpoint = root / "training" / "selected.pt"
        if args.stage != "preflight":
            immutable(root / "v912_link_protocol.json", {
                "source_run": str(args.source_run), "classifier_run": str(args.base_run),
                "qam_bits": args.qam_bits, "ldpc": False, "controller_nominal_esn0_db": [10, 15, 20],
                "output_checkpoint": str(checkpoint), "initial_guard_beta": 3.2, "independent_audit_beta": 3.2,
            })
        for stage in stages:
            write({"stage": stage, "status": "running"}, status_path)
            try:
                if run_v909.STOP:
                    raise KeyboardInterrupt("Stopped before the next stage")
                if stage == "preflight":
                    preflight(args)
                elif stage == "train":
                    train(args)
                else:
                    needs_checkpoint = stage == "evaluate" or any(v != "continuous" for v in args.control_variants)
                    if needs_checkpoint and not checkpoint.is_file():
                        raise FileNotFoundError(f"Run the training stage first: {checkpoint}")
                    if stage == "evaluate":
                        evaluate(args, checkpoint)
                    else:
                        control(args, checkpoint)
            except KeyboardInterrupt:
                write({"stage": stage, "status": "interrupted"}, status_path)
                return 130
            except Exception as error:
                write({"stage": stage, "status": "failed", "error": str(error)}, status_path)
                raise
            write({"stage": stage, "status": "completed"}, status_path)
        if args.stage != "preflight":
            print("V912_DIAGNOSTICS", package_diagnostics(root), flush=True)
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, run_v909.request_stop)
    signal.signal(signal.SIGINT, run_v909.request_stop)
    sys.exit(main())
