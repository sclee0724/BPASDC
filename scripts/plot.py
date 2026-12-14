"""Render graphs from a local experiment run directory."""

import argparse
import csv
from pathlib import Path
import sys

from model_io import ROOT
from public_figures import install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("paper", "sionna_qam", "sionna_codebook"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    folder = args.run_dir.expanduser().resolve()
    implementation = ROOT / "src" / args.experiment
    sys.path.insert(0, str(implementation))
    install()
    if args.experiment == "paper":
        from v902_plot import render
        render(folder)
        return
    if args.experiment == "sionna_qam":
        from v912_evaluate import plot_static
        tables = [folder / "evaluation/v912_static_results.csv"]
        if (folder / "v912_static_results.csv").is_file():
            tables = [folder / "v912_static_results.csv"]
    else:
        from v913_plots import make_report
        tables = sorted(folder.glob("**/v913_q_sweep.csv"))
    if not tables:
        raise FileNotFoundError(f"No completed evaluation table in {folder}")
    for table in tables:
        with table.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        text = {"variant", "channel", "decoder_mode", "model_digest", "reused_from"}
        for row in rows:
            for key, value in row.items():
                if key not in text:
                    row[key] = float(value) if value else None
            row["c"] = int(row["c"])
        if args.experiment == "sionna_qam":
            plot_static(rows, table.parent / "figures", measured=True)
        else:
            make_report(rows, table.parent, measured=True)
        print(f"Rendered {table.parent / 'figures'}")


if __name__ == "__main__":
    main()
