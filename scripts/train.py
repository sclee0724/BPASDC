"""Train the transceiver or adapt a Sionna link from the recorded source models."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from model_io import ROOT, read_manifest, verify


def command(args, extra):
    models = args.models_dir.expanduser().resolve()
    verify(models, read_manifest())
    if not args.data.expanduser().exists():
        raise FileNotFoundError(f"CIFAR-100 archive or extracted directory required: {args.data}")
    project = args.project_root.expanduser().resolve()
    output = project / "runs" / args.run_name
    if args.experiment == "transceiver":
        implementation = ROOT / "src/training"
        entry = "run_v76.py"
        recipe = ROOT / "configs/transceiver_training.json"
        source = models / "initialization"
        phase = ["--phase", "train", "--project-root", str(project), "--run-name", args.run_name]
        if args.preflight_only:
            phase.append("--preflight-only")
    else:
        implementation = ROOT / "src" / args.experiment
        entry = "run_v912.py" if args.experiment == "sionna_qam" else "run_v913.py"
        recipe = ROOT / "configs" / (args.experiment + "_training.json")
        source = models / "base"
        phase = ["--stage", "preflight" if args.preflight_only else "train", "--output", str(output)]
    argv = [sys.executable, str(ROOT / "scripts/_entry.py"), str(implementation / entry),
            "--gpu", args.gpu, "--source-run", str(source), "--base-run", str(models / "classifier"),
            "--data", str(args.data.expanduser().resolve()),
            "--cache-root", str(args.cache_root.expanduser().resolve()), *phase]
    for key, value in json.loads(recipe.read_text(encoding="utf-8")).items():
        option = key.replace("_", "-")
        if isinstance(value, bool):
            argv.append("--" + ("" if value else "no-") + option)
        else:
            argv.extend(("--" + option, str(value)))
    return [*argv, *extra], implementation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("transceiver", "sionna_qam", "sionna_codebook"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts/pretrained")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/cifar100")
    parser.add_argument("--run-name", default="transceiver_training")
    parser.add_argument("--preflight-only", action="store_true")
    args, extra = parser.parse_known_args()
    if Path(args.run_name).name != args.run_name or args.run_name in ("", ".", ".."):
        parser.error("--run-name must be one directory name")
    argv, directory = command(args, extra)
    raise SystemExit(subprocess.call(argv, cwd=directory))


if __name__ == "__main__":
    main()

