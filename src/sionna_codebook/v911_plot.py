"""Compare measured shift trajectories and original V906 terminal audits."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from v76_io import fingerprint, read
from v80_common import csvout
from v908_audit_report import score_trace
from v910_plot import METHODS, csv_rows, summarize
from v911_cases import COMMON_PROFILE, SNR_SPECIFIC


def load_results(root):
    plan = {fingerprint(job)[:16]: job for job in read(root / "plan.json")}
    summaries = {p.parent.name: p for p in (root / "traces").glob("*/summary.json")}
    if summaries.keys() != plan.keys():
        raise ValueError("Finish all planned V911 traces before rendering the comparison")
    traces = defaultdict(list)
    guards, pair_streams = {}, {}
    for trace_id, job in plan.items():
        path = summaries[trace_id]
        summary = read(path)
        fields = ("snr", "profile", "schedule", "thresholds", "method", "replicate", "scenario")
        if job["scenario"] != "awgn_to_rayleigh" or any(summary[f] != job[f] for f in fields):
            raise ValueError(f"Trace does not match the AWGN-to-Rayleigh plan: {trace_id}")
        key = (job["snr"], job["profile"])
        audit = next(r for r in score_trace(summary, thresholds=job["thresholds"])
                     if r["endpoint"] == "v906_local24" and r["acc_beta"] == 3.2)
        rounds = csv_rows(path.with_name("rounds.csv")) if summary["rounds"] else []
        if len(rounds) != summary["rounds"]:
            raise ValueError(f"Unexpected round count: {trace_id}")
        pair_key = (*key, job["replicate"])
        streams = [(r["round"], r["context_for_audit_only"], r["randomness_key"]) for r in rounds]
        paired = pair_streams.setdefault(pair_key, streams)
        overlap = min(len(paired), len(streams))
        if paired[:overlap] != streams[:overlap]:
            raise ValueError(f"The two policies do not share channel streams: {pair_key}")

        change = job["schedule"][0][0] + 1
        audit["operating_R"] = mean(float(r["query_r"]) for r in rounds[-20:]) if rounds else None
        result = summarize(audit, rounds, change, job["thresholds"])
        result.update(snr=job["snr"], planned_rounds=sum(n for n, _ in job["schedule"]),
                      observed_rounds=len(rounds), audit_images=audit["audit_image_count"],
                      acc_pass=audit.get("acc_pass"), psnr_pass=audit.get("psnr_pass"),
                      latency_pass=audit.get("latency_pass"), lower_R_pass=audit["lower_R_pass"])
        traces[key].append((result, rounds))
        for action, certificates in summary["guard"]["certificates"].items():
            for cert in certificates:
                guards[(*key, action, cert["context"])] = dict(
                    snr=job["snr"], profile=job["profile"], action=action, context=cert["context"],
                    passed=cert["passed"], psnr_lower_db=cert["lower"][0], acc_lower=cert["lower"][1],
                    latency_upper_ms=cert["latency_upper"], guard_images=cert["n"], guard_beta=cert["beta"],
                )
    return traces, list(guards.values())


def plot_metric(ax, traces, key, scale, violation):
    for method, (_, color) in METHODS.items():
        by_round = defaultdict(list)
        breaches = []
        for trial, rounds in traces:
            if trial["method"] != method:
                continue
            for row in rounds:
                number, value = int(row["round"]), float(row[key]) * scale
                by_round[number].append(value)
                if violation and row[violation].lower() == "true":
                    breaches.append((number, value))
        x = sorted(by_round)
        if not x:
            continue
        is_rate = key == "query_r"
        ax.fill_between(x, [min(by_round[t]) for t in x], [max(by_round[t]) for t in x],
                        color=color, alpha=.14, linewidth=0, step="mid" if is_rate else None)
        ax.plot(x, [mean(by_round[t]) for t in x], color=color, linewidth=1.65,
                drawstyle="steps-mid" if is_rate else "default")
        if breaches:
            ax.scatter(*zip(*breaches), marker="x", color=color, s=14, linewidths=.9, zorder=5)


def add_audit_table(ax, traces):
    ax.set_axis_off()
    values = []
    for method, (name, _) in METHODS.items():
        rows = [r for r, _ in traces if r["method"] == method]
        started = sum(r["observed_rounds"] > 0 for r in rows)
        low = sum(r["lower_R_pass"] for r in rows)
        high = sum(r["outcome"] == "certified_guard_only" for r in rows)
        exposures = sum(r["post_shift_rounds"] for r in rows)
        breaches = sum(r["post_shift_raw_violations"] for r in rows)
        values.append([name, f"{started}/{len(rows)}", f"{breaches}/{exposures}" if exposures else "—",
                       f"{low}/{len(rows)}", f"{high}/{len(rows)}"])
    table = ax.table(cellText=values, colLabels=["Method", "Started", "Post breaches", "Low R pass", "R = 0.5 pass"],
                     cellLoc="center", bbox=(0, .08, 1, .77), colWidths=(.19, .15, .23, .20, .23))
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#fbfcfd")
        cell.set_facecolor("#e1ecef" if row == 0 else "#f1f6f7")
        color = list(METHODS.values())[row - 1][1] if row and not col else "#183147"
        cell.set_text_props(color=color, fontweight="bold" if row == 0 or col == 0 else "normal")


def plot_grid(output, traces, guards, profiles, title, stem, measured, link_label=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    metrics = [("query_r", "Transmitted R", 1, None), ("psnr_db", "PSNR (dB)", 1, "psnr_violation"),
               ("accuracy", "Accuracy (%)", 100, "accuracy_violation")]
    muted, limit = "#486174", "#af3946"
    fig, axes = plt.subplots(4, 3, figsize=(15, 8.5), sharey="row",
                             gridspec_kw={"height_ratios": [1, 1, 1, .59]})
    fig.patch.set_facecolor("#fbfcfd")
    for col, (snr, profile) in enumerate(profiles.items()):
        trials = traces[(snr, profile)]
        first = trials[0][0]
        target, acc = first["psnr_target"], first["acc_target"] * 100
        change, end = first["shift_round"], first["planned_rounds"]
        before_fraction = (change - 1) / end
        ray_guard = [r for r in guards if (r["snr"], r["profile"], r["context"]) ==
                     (snr, profile, f"rayleigh{snr:g}")]
        has_rounds = any(rows for _, rows in trials)
        axes[0, col].set_title(f"{snr:g} dB  ·  {target:g} dB PSNR / {acc:g}% Acc",
                               weight="bold", fontsize=12, color="#183147", pad=25)
        for label, x in (("AWGN", before_fraction / 2), ("Slow Rayleigh", (1 + before_fraction) / 2)):
            axes[0, col].text(x, 1.035, label, transform=axes[0, col].transAxes,
                              ha="center", fontsize=9, color=muted)
        for i, (key, label, scale, violation) in enumerate(metrics):
            ax = axes[i, col]
            ax.axvspan(change - .5, end + .5, color="#e8f1f3")
            ax.axvline(change - .5, ls=":", lw=1, color=muted)
            if i:
                ax.axhline(target if i == 1 else acc, ls="--", color=limit, lw=1.05)
            plot_metric(ax, trials, key, scale, violation)
            if not has_rounds:
                explanation = "No safe start"
                if ray_guard and i:
                    field = "psnr_lower_db" if i == 1 else "acc_lower"
                    unit = " dB" if i == 1 else "%"
                    bound = max(r[field] for r in ray_guard) * scale
                    explanation = f"Best Rayleigh seed lower bound\n{bound:.2f}{unit}"
                ax.text(.54, .60, explanation, ha="center", va="center", transform=ax.transAxes,
                        color=muted, fontsize=9, bbox={"facecolor": "#fbfcfd", "edgecolor": "none", "alpha": .9})
            ax.set_xlim(.5, end + .5)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.grid(axis="y", color="#d0dce1", lw=.7, alpha=.72)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#aabcc7")
            ax.tick_params(length=0, colors=muted, labelbottom=i == 2)
            if col == 0:
                ax.set_ylabel(label, color="#183147")
        axes[2, col].set_xlabel("Controller round", color=muted)
        add_audit_table(axes[3, col], trials)
    axes[0, 0].set_ylim(.045, .53)
    source = "Fresh neural measurements" if measured else "ANALYTIC ENGINEERING FIXTURE"
    if link_label:
        source += " · " + link_label
    fig.text(.075, .953, title, fontsize=21, color="#183147", weight="bold")
    fig.text(.075, .916, f"{source}  ·  Each column keeps SNR fixed through the shift  ·  V906 independent audit β=3.2",
             fontsize=10, color=muted)
    handles = [Line2D([0], [0], color=color, lw=2, label=label) for label, color in METHODS.values()]
    handles += [Line2D([0], [0], color=limit, ls="--", label="QoS threshold"),
                Line2D([0], [0], color=muted, marker="x", ls="", label="Individual breach")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .899), ncol=4, frameon=False, fontsize=9)
    fig.text(.075, .034, "Lines are means of available runs and shading is min–max. Tables include all planned "
             "replicates. The 20 dB case is shared by both figures.", color=muted, fontsize=9)
    fig.subplots_adjust(left=.075, right=.985, top=.79, bottom=.076, hspace=.42, wspace=.12)
    for extension in ("png", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=155)
    plt.close(fig)


def render(root, *, make_figure=True):
    root = Path(root)
    traces, guards = load_results(root)
    csvout([row for pairs in traces.values() for row, _ in pairs], root / "v911_shift_trials.csv")
    csvout(guards, root / "v911_guard_limits.csv")
    if make_figure:
        output = root / "figures"
        output.mkdir(exist_ok=True)
        settings = read(root / "settings.json")
        measured = settings["execution"] == "actual_neural_per_query"
        link = settings.get("link", {}).get("label", "")
        version = {"91.2": "V912", "91.3": "V913"}.get(settings["version"], "V911")
        plot_grid(output, traces, guards, SNR_SPECIFIC, f"{version} | Channel shift with SNR-specific QoS",
                  "v911_shift_multisnr", measured, link)
        common = {snr: COMMON_PROFILE for snr in SNR_SPECIFIC}
        plot_grid(output, traces, guards, common, f"{version} | Channel shift with common QoS",
                  "v911_shift_common_qos", measured, link)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    render(args.run)
