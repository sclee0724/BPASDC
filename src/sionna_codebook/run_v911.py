"""Run paired SafeBO with an AWGN-to-Rayleigh shift at 10, 15 and 20 dB."""

import signal
import sys

import run_v909
from v911_cases import PROFILES_BY_SNR
from v911_plot import render


def main(argv=None):
    remaining = sys.argv[1:] if argv is None else argv
    if "-h" in remaining or "--help" in remaining:
        print("V911 compares fixed 35 dB / 79% and predeclared SNR-specific QoS.")
    defaults = [
        "--gpu", "0", "--runs", "3", "--seed", "910020", "--output", "runs/v911_multisnr_gpu0",
        "--reference-grid", "none",
    ]
    profiles = sorted({profile for names in PROFILES_BY_SNR.values() for profile in names})
    fixed = [
        "--snrs", ",".join(str(snr) for snr in PROFILES_BY_SNR),
        "--psnr-thresholds", "31,34,35", "--acc-thresholds", "75,77,79",
        "--profiles", ",".join(profiles), "--scenarios", "awgn_to_rayleigh", "--finishers", "local24",
        "--operating-psnr-betas", "3.2", "--operating-acc-betas", "2.8",
    ]
    return run_v909.main(
        [*defaults, *remaining, *fixed], version="91.1", extra_report=render,
        profiles_by_snr=PROFILES_BY_SNR,
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, run_v909.request_stop)
    signal.signal(signal.SIGINT, run_v909.request_stop)
    sys.exit(main())
