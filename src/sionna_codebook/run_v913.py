"""Train and evaluate independent PADC-style codebooks on BPASDC."""

import argparse
from importlib.metadata import version
import signal
import sys

from device_bootstrap import server_run_lock
import run_v909
import run_v912
from v76_io import read, write
from v80_common import immutable


Q_LEVELS = (64, 128, 256)


def parser():
    from pathlib import Path

    p = run_v912.parser(padc=True)
    p.description = __doc__
    p.set_defaults(output=Path(__file__).resolve().parent / "runs/v913_padc_gpu0",
                   demapper_epochs=2, joint_epochs=4, encoder_epochs=12, train_batch_size=32)
    p.add_argument("--q-levels", default="64,128,256", help="Independent codebook sizes to train and evaluate")
    p.add_argument("--calibration-images", type=int, default=64,
                   help="Fixed training-only images used for TX gain calibration")
    p.add_argument("--control-q", type=int, choices=Q_LEVELS, help="Codebook for the standalone control stage")
    return p


def arm_backend(args, output, q):
    from v912_backend import RadioBackend

    return RadioBackend(argparse.Namespace(**{**vars(args), "output": output, "quant_levels": q}))


def preflight(args):
    result = []
    for q in args.q_levels:
        backend = arm_backend(args, args.output / "preflight" / f"Q{q}", q)
        backend.set_variant("qam_neural")
        for context, action in (("awgn10", "c6_slim"), ("rayleigh15", "c16_balanced"),
                                ("awgn20", "c48_quality"), ("rayleigh20", "c48_quality")):
            sample = backend.measure(context, action, "preflight", backend.roles["guard"][:16],
                                     ["v913-preflight", args.seed, context, action])
            if sample["ber"] is None or sample["bits_per_symbol"] != q.bit_length() - 1:
                raise RuntimeError(f"Unexpected link accounting for Q{q}")
            if sample["data_symbols_per_image"] != int(action.split("_")[0][1:]) * 32:
                raise RuntimeError(f"Unexpected symbol count for Q{q}")
            result.append(dict(q=q, context=context, action=action,
                               psnr=float(sample["values"][:, 0].mean()),
                               accuracy=float(sample["values"][:, 1].mean()),
                               ber=float(sample["ber"].mean()), hardware=backend.hardware))
        backend.verify_frozen()
    write(dict(status="passed", profile=args.profile, sionna=version("sionna-no-rt"), checks=result),
          args.output / "preflight" / "status.json")
    print("V913_PREFLIGHT_PASSED", args.q_levels, result[-1]["hardware"], flush=True)


def train(args):
    from v912_train import fine_tune

    for q in args.q_levels:
        if run_v909.STOP:
            raise KeyboardInterrupt("Stopped before the next codebook")
        arm = args.output / f"Q{q}"
        backend = arm_backend(args, arm / "training", q)
        print(f"V913_TRAIN_Q{q}", flush=True)
        selection = fine_tune(args, backend.core, backend.model, backend.classifier, backend.cfg,
                              backend.radio, backend.data, arm, stop=lambda: run_v909.STOP)
        print(f"V913_SELECTED_Q{q}", selection["selected_epoch"], selection["selected_stage"],
              {"psnr": selection["validation"]["mean_psnr"],
               "accuracy": selection["validation"]["mean_accuracy"]}, flush=True)
        del backend


def evaluate(args):
    from v912_evaluate import evaluate_static
    from v913_plots import make_report

    original = args.output / "evaluation"
    snrs = sorted(args.snrs)
    output = original if snrs == [10., 15., 20.] else args.output / (
        "evaluation_snr_" + "_".join(f"{snr:g}" for snr in snrs)
    )
    settings = argparse.Namespace(**{**vars(args), "no_figures": True})
    variants = [("continuous", "continuous", None, args.q_levels[0])]
    for q in args.q_levels:
        checkpoint = args.output / f"Q{q}" / "training" / "selected.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Train Q{q} before evaluation: {checkpoint}")
        variants.append((f"q{q}", "qam_neural", checkpoint, q))
    sweep, image_ids, source_digests = [], None, None
    for name, mode, checkpoint, q in variants:
        stage = output / name
        backend = arm_backend(args, stage, q)
        reuse = None
        if output != original:
            reuse = [original / name]
            reuse.extend(folder / name for folder in sorted(args.output.glob("evaluation_snr_*"))
                         if folder.is_dir() and folder != output)
        results = evaluate_static(backend, settings, stage, checkpoint, stop=lambda: run_v909.STOP,
                                  variants=[(name, mode, checkpoint)],
                                  reuse_from=reuse)
        current_ids = read(stage / "static_test_images.json")
        current_digests = (backend.source_model_digest, backend.classifier_digest)
        if image_ids is not None and (image_ids != current_ids or source_digests != current_digests):
            raise ValueError("The Q sweep does not share source weights, classifier and test images")
        image_ids, source_digests = current_ids, current_digests
        sweep.extend(dict(row, quant_levels=None if checkpoint is None else q) for row in results)
        del backend
    make_report(sweep, output, measured=not args.cpu_neural_smoke)
    print("V913_Q_SWEEP", output / "v913_q_sweep.csv", flush=True)


def control(args):
    q = args.control_q or args.q_levels[0]
    arm_root = args.output / f"Q{q}"
    checkpoint = arm_root / "training" / "selected.pt"
    if q not in args.q_levels or not checkpoint.is_file():
        raise FileNotFoundError(f"Run the Q{q} training stage first: {checkpoint}")
    run_v912.control(argparse.Namespace(**{**vars(args), "output": arm_root}),
                     checkpoint, codebook_order=q)


def main(argv=None):
    args = parser().parse_args(argv)
    run_v912.normalize(args)
    q_levels = list(map(int, args.q_levels.split(",")))
    if not q_levels or len(q_levels) != len(set(q_levels)) or set(q_levels) - set(Q_LEVELS):
        raise ValueError("--q-levels must be a comma-separated subset of 64,128,256")
    args.q_levels = sorted(q_levels)
    if args.calibration_images < 2:
        raise ValueError("--calibration-images must be at least two")
    stages = ("train", "evaluate") if args.stage == "all" else (args.stage,)
    status = args.output / ("preflight_run_status.json" if args.stage == "preflight" else "v913_run_status.json")
    with server_run_lock(args.output):
        if args.stage != "preflight":
            immutable(args.output / "v913_protocol.json", dict(
                Q=args.q_levels, source_run=str(args.source_run), classifier_run=str(args.base_run),
                codebook="trainable complex nearest-neighbor; neural bit LLR and soft latent",
                ldpc=False, train_esn0_db=[10, 20], tx_gain="training-only fixed images; rate/SNR lookup",
            ))
        for stage in stages:
            write(dict(stage=stage, status="running"), status)
            try:
                if run_v909.STOP:
                    raise KeyboardInterrupt("Stopped before the next stage")
                {"preflight": preflight, "train": train, "evaluate": evaluate, "control": control}[stage](args)
            except KeyboardInterrupt:
                write(dict(stage=stage, status="interrupted"), status)
                return 130
            except Exception as error:
                write(dict(stage=stage, status="failed", error=str(error)), status)
                raise
            write(dict(stage=stage, status="completed"), status)
        if args.stage != "preflight":
            print("V913_DIAGNOSTICS", run_v912.package_diagnostics(args.output, "v913_diagnostics.zip"),
                  flush=True)
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGINT, run_v909.request_stop)
    signal.signal(signal.SIGTERM, run_v909.request_stop)
    sys.exit(main())
