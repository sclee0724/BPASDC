"""Run paired SafeBO trajectories across one known AWGN to Rayleigh change."""

import argparse
import signal
import sys

import run_v909
from v910_plot import render


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--psnr-target", type=int, choices=(31, 35), default=35)
    focus, remaining = parser.parse_known_args(argv)
    if any(flag in remaining for flag in ("--help", "-h")):
        print("V910: --psnr-target {31,35} (default 35). Other runner options follow.")
    defaults = [
        "--runs", "3", "--seed", "910020", "--output", "runs/v910_shift20_gpu1",
        "--reference-grid", "none",
    ]
    fixed = [
        "--psnr-thresholds", str(focus.psnr_target), "--acc-thresholds", "79",
        "--snrs", "20", "--scenarios", "awgn_to_rayleigh", "--finishers", "local24",
        "--operating-psnr-betas", "3.2", "--operating-acc-betas", "2.8",
    ]
    return run_v909.main(
        [*defaults, *remaining, *fixed], study_profile=f"P{focus.psnr_target}_A79",
        version="91.0", extra_report=render,
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, run_v909.request_stop)
    signal.signal(signal.SIGINT, run_v909.request_stop)
    sys.exit(main())
