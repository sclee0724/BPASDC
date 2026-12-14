"""Run the preserved paper or Sionna experiment with portable artifact paths."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from model_io import ROOT, digest, read_manifest, verify


def command(args, extra):
    models = args.models_dir.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else ROOT / "runs" / args.experiment
    implementation = ROOT / "src" / args.experiment
    if args.experiment == "paper":
        entry, selection = "run_v902.py", ["--phase", args.phase]
    elif args.experiment == "sionna_qam":
        entry, selection = "run_v912.py", ["--stage", args.stage]
    else:
        entry, selection = "run_v913.py", ["--stage", args.stage]
    if not (args.experiment == "paper" and args.phase == "plot"):
        verify(models, read_manifest())
        if args.data is None:
            raise ValueError("Pass --data with the local CIFAR-100 archive or extracted directory")
        weights = models / ("qam" if args.experiment == "sionna_qam" else "codebook")
        if args.experiment != "paper":
            patterns = ["training/selected.pt"] if args.experiment == "sionna_qam" else [f"Q{q}/training/selected.pt" for q in (64, 128, 256)]
            for relative in patterns:
                source, destination = weights / relative, output / relative
                if source.resolve() == destination.resolve():
                    raise ValueError("The output run must be separate from the published model folder")
                if args.use_run_checkpoints:
                    if not destination.is_file():
                        raise FileNotFoundError(f"No trained checkpoint in this run: {destination}")
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if digest(destination) != digest(source):
                        raise ValueError(f"This output already contains a different selected model: {destination}")
                else:
                    shutil.copyfile(source, destination)
    result = [sys.executable, str(ROOT / "scripts/_entry.py"), str(implementation / entry), "--gpu", args.gpu, "--output", str(output),
              "--source-run", str(models / "base"), "--base-run", str(models / "classifier"),
              "--cache-root", str(args.cache_root.expanduser().resolve()), *selection]
    if args.data is not None:
        result.extend(("--data", str(args.data.expanduser().resolve())))
    return [*result, *extra], implementation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("paper", "sionna_qam", "sionna_codebook"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts/pretrained")
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/cifar100")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("all", "control", "reference", "plot"), default="all")
    parser.add_argument("--stage", choices=("preflight", "evaluate"), default="evaluate")
    parser.add_argument("--use-run-checkpoints", action="store_true",
                        help="Evaluate the Sionna checkpoints trained in --output instead of copying the published selection")
    args, extra = parser.parse_known_args()
    argv, directory = command(args, extra)
    raise SystemExit(subprocess.call(argv, cwd=directory))


if __name__ == "__main__":
    main()
