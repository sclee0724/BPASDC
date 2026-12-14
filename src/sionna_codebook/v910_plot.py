"""Plot logged transceiver queries and their fixed independent audit results."""

import argparse
import csv
from pathlib import Path

from v76_io import read
from v80_common import csvout


METHODS = {"no_reset": ("No reset", "#076b88"), "reset": ("Reset", "#b85629")}
OUTCOMES = {
    "certified_lower_r": "Pass at low R",
    "certified_guard_only": "Pass at R=0.5",
    "abstain_audit_failed": "Audit failed",
    "guard_infeasible": "No safe start",
    "abstained_no_eligible_action": "Stopped / no candidate",
    "abstain_no_proposal": "No candidate",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def selected_trials(root, case):
    records = csv_rows(root / "audit_factorial_trials.csv")
    return sorted(
        (r for r in records
         if r["beta_case"] == case and float(r["snr"]) == 20
         and r["scenario"] == "awgn_to_rayleigh" and r["endpoint"] == "v906_local24"
         and float(r["psnr_beta"]) == float(r["acc_beta"]) == 3.2),
        key=lambda r: (int(r["replicate"]), r["method"]),
    )


def summarize(trial, rounds, change, thresholds):
    before = [r for r in rounds if int(r["round"]) < change]
    after = [r for r in rounds if int(r["round"]) >= change]
    flags = [r["raw_violation"].lower() == "true" for r in after]
    stable_start = next(
        (int(after[i]["round"]) - change for i in range(len(flags) - 4) if not any(flags[i:i + 5])),
        None,
    )
    # A run can finish without any audited candidate. In that case the shared
    # CSV schema omits the measurement columns when there were no audits at all.
    result = {name: trial.get(name) for name in (
        "trace_id", "profile", "method", "replicate", "status", "frozen_action", "frozen_R",
        "outcome", "recommended_R", "audit_acc_mean", "audit_acc_lower", "audit_psnr_lower",
    )}
    result.update(
        shift_round=change, psnr_target=thresholds[0], acc_target=thresholds[1],
        pre_shift_last_psnr_db=before[-1]["psnr_db"] if before else None,
        first_shift_psnr_db=after[0]["psnr_db"] if after else None,
        pre_shift_last_accuracy=before[-1]["accuracy"] if before else None,
        first_shift_accuracy=after[0]["accuracy"] if after else None,
        post_shift_rounds=len(after), post_shift_raw_violations=sum(flags),
        post_shift_psnr_violations=sum(r["psnr_violation"].lower() == "true" for r in after),
        post_shift_acc_violations=sum(r["accuracy_violation"].lower() == "true" for r in after),
        post_shift_latency_violations=sum(r["latency_violation"].lower() == "true" for r in after),
        first_five_clear_round_delay=stable_start, tail_R_last_20=trial["operating_R"],
    )
    return result


def load_traces(root, case):
    trials = selected_trials(root, case)
    if not trials:
        raise ValueError("Missing 20 dB AWGN-to-Rayleigh V906 endpoint trials")
    baseline = read(root / "traces" / trials[0]["trace_id"] / "summary.json")
    change = baseline["schedule"][0][0] + 1
    thresholds = baseline["thresholds"]
    traces = []
    for trial in trials:
        path = root / "traces" / trial["trace_id"]
        summary = read(path / "summary.json")
        if (summary["thresholds"], summary["schedule"]) != (thresholds, baseline["schedule"]):
            raise ValueError("The comparison requires the same shift and QoS limits in every trace")
        rounds = csv_rows(path / "rounds.csv") if int(trial["rounds"]) else []
        if len(rounds) != int(trial["rounds"]):
            raise ValueError(f"Round count does not match the audit report for {trial['trace_id']}")
        traces.append((summarize(trial, rounds, change, thresholds), rounds))
    return traces, change, thresholds, sum(n for n, _ in baseline["schedule"])


def draw(fig, traces, change, thresholds, last_round, heading, execution):
    from collections import defaultdict
    from statistics import mean

    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, muted, limit = "#183147", "#4b6576", "#ad3b47"
    axes = fig.subplots(
        4, 1, gridspec_kw={"height_ratios": [1, 1, 1, max(0.87, 0.18 * len(traces))]},
    )
    metrics = [
        ("query_r", "Transmitted R", 1, None, None),
        ("psnr_db", "PSNR (dB)", 1, thresholds[0], "psnr_violation"),
        ("accuracy", "Accuracy (%)", 100, thresholds[1] * 100, "accuracy_violation"),
    ]
    for ax, (key, label, scale, target, violation) in zip(axes[:3], metrics):
        ax.axvspan(change - .5, last_round + .5, color="#e9f1f3", alpha=.72, zorder=0)
        ax.axvline(change - .5, color="#506a7d", linestyle=":", linewidth=1)
        if target is not None:
            ax.axhline(target, color=limit, linestyle="--", linewidth=1.15)
            ax.annotate(f"{target:g}", (1, target), xycoords=("axes fraction", "data"),
                        xytext=(5, 1), textcoords="offset points", color=limit, fontsize=9)
        for method, (_, color) in METHODS.items():
            samples = defaultdict(list)
            breaches = []
            for summary, rounds in traces:
                if summary["method"] != method:
                    continue
                for row in rounds:
                    t, value = int(row["round"]), float(row[key]) * scale
                    samples[t].append(value)
                    if violation and row[violation].lower() == "true":
                        breaches.append((t, value))
            x = sorted(samples)
            ax.fill_between(x, [min(samples[t]) for t in x], [max(samples[t]) for t in x],
                            color=color, alpha=.13, linewidth=0, step="mid" if key == "query_r" else None)
            ax.plot(x, [mean(samples[t]) for t in x], color=color, linewidth=1.75,
                    drawstyle="steps-mid" if key == "query_r" else "default")
            if breaches:
                ax.scatter(*zip(*breaches), color=color, marker="x", s=24, linewidths=1.1, zorder=5)
        if not any(rounds for _, rounds in traces):
            ax.text(.5, .52, "No traces started", transform=ax.transAxes, ha="center", color=muted)
        ax.set_ylabel(label, color=ink)
        ax.set_xlim(.5, last_round + .5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        ax.grid(axis="y", color="#dbe5e9", linewidth=.7, alpha=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#aabcc7")
        ax.tick_params(colors=muted, length=0, labelbottom=ax is axes[2], pad=5)
    axes[0].set_ylim(.04, .53)
    axes[0].text((change + .5) / (2 * last_round), 1.045, "AWGN", transform=axes[0].transAxes,
                 ha="center", color=muted, fontweight="bold")
    axes[0].text((change + last_round) / (2 * last_round), 1.045, f"Slow Rayleigh from round {change}",
                 transform=axes[0].transAxes, ha="center", color=muted, fontweight="bold")
    axes[2].set_xlabel("Controller round", color=muted)

    table_axis = axes[3]
    table_axis.set_axis_off()
    table_axis.set_title("V906 candidate and independent audit (β = 3.2)", loc="left",
                         fontweight="bold", color=ink, fontsize=11, pad=9)
    table_rows = []
    for result, _ in traces:
        def fmt(field, scale=1, digits=3):
            return f"{float(result[field]) * scale:.{digits}f}" if result[field] else "—"

        table_rows.append([
            f'{int(result["replicate"]) + 1} · {METHODS[result["method"]][0]}',
            fmt("tail_R_last_20"), fmt("frozen_R"), fmt("audit_psnr_lower", digits=2),
            fmt("audit_acc_lower", scale=100, digits=2), OUTCOMES.get(
                result["outcome"], OUTCOMES.get(result["status"], result["outcome"])),
            f'{result["post_shift_raw_violations"]}/{result["post_shift_rounds"]}'
            if result["post_shift_rounds"] else "—",
        ])
    table = table_axis.table(cellText=table_rows,
                             colLabels=["Pair / method", "Tail R", "Candidate R", "PSNR lower (dB)",
                                        "Acc lower (%)", "Audit outcome", "Post-shift violations"],
                             cellLoc="center", colLoc="center", bbox=[0, 0, 1, 1],
                             colWidths=[.16, .09, .105, .155, .13, .16, .20])
    table.auto_set_font_size(False)
    table.set_fontsize(8.4)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("#fbfcfd")
        cell.set_facecolor("#e3edf1" if i == 0 else "#f0f5f7" if i % 2 else "#f8fafb")
        cell.set_text_props(color=ink, fontweight="bold" if i == 0 else "normal")
    fig.patch.set_facecolor("#fbfcfd")
    fig.text(.095, .96, heading, color=ink, fontsize=19, weight="bold")
    fig.text(.095, .926, f"{execution}  ·  Nominal SNR 20 dB  ·  QoS {thresholds[0]:g} dB / "
             f"{100 * thresholds[1]:g}% / {thresholds[2]:g} ms", color=muted, fontsize=9.8)
    handles = [Line2D([0], [0], color=color, label=label, linewidth=2) for label, color in METHODS.values()]
    handles += [Line2D([0], [0], color=limit, linestyle="--", label="QoS threshold"),
                Line2D([0], [0], color=muted, marker="x", linestyle="", label="Measured breach")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .905),
               ncol=4, frameon=False, fontsize=9)
    fig.text(.095, .032, "Lines show replicate means; bands show min–max. Breach markers retain individual runs. "
             "Tail R averages the last 20 rounds.", color=muted, fontsize=8.8)
    fig.subplots_adjust(left=.095, right=.955, top=.835, bottom=.072, hspace=.42)


def render(root, *, stem="v910_shift_comparison"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    traces, change, thresholds, last_round = load_traces(root, "P32_A28")
    settings = read(root / "settings.json")
    real = settings["execution"] == "actual_neural_per_query"
    execution = "Fresh online neural measurements"
    if not real:
        execution = "ENGINEERING FIXTURE — NOT NEURAL RESULTS"
    version = "V910" if settings["version"] == "91.0" else "V909 reference run"
    fig = plt.figure(figsize=(12, max(9.4, 8.4 + .18 * len(traces))))
    draw(fig, traces, change, thresholds, last_round,
         f"{version}  |  AWGN to Rayleigh channel shift", execution)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(dest / f"{stem}.{suffix}", dpi=165)
    plt.close(fig)
    csvout([result for result, _ in traces], root / f"{stem}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed run directory")
    args = parser.parse_args()
    render(args.run)
