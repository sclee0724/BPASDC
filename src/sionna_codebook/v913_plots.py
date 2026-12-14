"""Compare Q64/Q128/Q256 and the original continuous BPASDC."""

from pathlib import Path

from v80_common import csvout


COLORS = {"continuous": "#456178", "q64": "#b45739", "q128": "#7160a1", "q256": "#12786f"}
LABELS = {"continuous": "V76 continuous", "q64": "Q64", "q128": "Q128", "q256": "Q256"}
CHANNELS = (("awgn", "AWGN"), ("rayleigh", "Slow Rayleigh"))


def plot_by_snr(plt, key, figure_dir, mode, metric_spec, cs, snrs, displayed, handles, heading):
    metric, ylabel, suffix, scale = metric_spec
    columns = min(4, len(cs))
    nrows = (len(cs) + columns - 1) // columns
    height = 2.9 * nrows + 1.35
    ticks = snrs if len(snrs) <= 6 else [snr for snr in snrs if snr % 5 == 0 or snr in (snrs[0], snrs[-1])]
    figure_dir.mkdir(parents=True, exist_ok=True)
    for channel, label in CHANNELS:
        fig, axes = plt.subplots(nrows, columns, figsize=(max(5.4, 3.2 * columns), height),
                                 squeeze=False, sharey=True)
        fig.patch.set_facecolor("#fbfcfd")
        for i, (ax, c) in enumerate(zip(axes.flat, cs)):
            for variant in displayed:
                samples = [key[variant, channel, snr, mode, c][metric] for snr in snrs]
                ax.plot(snrs, [scale * value for value in samples], color=COLORS[variant],
                        ls="--" if variant == "continuous" else "-", lw=1.75, marker="o", ms=3.9)
            ax.set_title(f"R = {c / 96:.3f} (c={c})")
            ax.set_xticks(ticks)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d8e2e7", lw=.65)
            if i % columns == 0:
                ax.set_ylabel(ylabel)
        for ax in list(axes.flat)[len(cs):]:
            ax.set_visible(False)
        if metric == "ber":
            axes[0, 0].set_ylim(bottom=0)
        if metric == "accuracy":
            axes[0, 0].set_ylim(top=100)
        fig.suptitle(f"{label} · {mode} decoder", y=1 - .14 / height, fontsize=15, weight="bold")
        fig.text(.5, 1 - .52 / height, f"{heading} · each marker is a measured point", ha="center",
                 fontsize=10, color="#51697a")
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1 - .62 / height),
                   ncol=len(handles), frameon=False)
        fig.supxlabel("Nominal Es/N0 (dB)")
        fig.subplots_adjust(left=.086, right=.98, top=1 - 1.27 / height, bottom=.59 / height,
                            wspace=.17, hspace=.38)
        fig.savefig(figure_dir / f"v913_snr_{channel}_{mode}_{suffix}.png", dpi=155, facecolor=fig.get_facecolor())
        plt.close(fig)


def make_report(rows, output, *, measured):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(output)
    variants = [name for name in COLORS if any(r["variant"] == name for r in rows)]
    cs = sorted({r["c"] for r in rows})
    snrs = sorted({r["snr_esn0_db"] for r in rows})
    modes = list(dict.fromkeys(r["decoder_mode"] for r in rows))
    key = {(r["variant"], r["channel"], r["snr_esn0_db"], r["decoder_mode"], r["c"]): r for r in rows}
    expected = {(v, ch, snr, mode, c) for v in variants for ch in ("awgn", "rayleigh")
                for snr in snrs for mode in modes for c in cs}
    if set(key) != expected or len(rows) != len(expected):
        raise ValueError("Q sweep cells must share a complete rate, SNR and mode grid")
    csvout(rows, output / "v913_q_sweep.csv")
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)

    title = [("psnr_db", "PSNR (dB)", "psnr", 1), ("accuracy", "Accuracy (%)", "acc", 100),
             ("ber", "Uncoded BER (%)", "ber", 100)]
    # Keep the rate-axis comparison readable. The SNR-axis figures and CSV
    # retain all measurements even when the SNR grid is dense.
    rate_plot_snrs = snrs if len(snrs) <= 4 else [snrs[0], snrs[len(snrs) // 2], snrs[-1]]
    for mode in modes:
        for metric_spec in title:
            metric, ylabel, suffix, scale = metric_spec
            displayed = [v for v in variants if metric != "ber" or v != "continuous"]
            fig, axes = plt.subplots(2, len(rate_plot_snrs), figsize=(max(5.7, 3.8 * len(rate_plot_snrs)), 6.0),
                                     sharex=True, sharey=True, squeeze=False)
            fig.patch.set_facecolor("#fbfcfd")
            for i, (channel, label) in enumerate(CHANNELS):
                for j, snr in enumerate(rate_plot_snrs):
                    ax = axes[i, j]
                    for variant in displayed:
                        scores = [key[variant, channel, snr, mode, c][metric] for c in cs]
                        ax.plot([c / 96 for c in cs], [scale * value for value in scores],
                                color=COLORS[variant], ls="--" if variant == "continuous" else "-",
                                lw=1.75, marker="o", ms=3.9)
                    ax.set_title(f"{label} · {snr:g} dB", fontsize=11)
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.set_axisbelow(True)
                    ax.grid(axis="y", color="#d8e2e7", lw=.65)
                    if j == 0:
                        ax.set_ylabel(ylabel)
                    if i == 1:
                        ax.set_xlabel("Nominal rate R = c/96")
            if metric == "ber":
                axes[0, 0].set_ylim(bottom=0)
            if metric == "accuracy":
                axes[0, 0].set_ylim(top=100)
            heading = "CIFAR-100 test measurements" if measured else "SYNTHETIC ENGINEERING CHECK"
            fig.text(.075, .938, f"V913 | {ylabel} across learned codebooks", fontsize=18, weight="bold",
                     color="#1d3446")
            fig.text(.075, .886, f"{heading}  ·  {mode} decoder  ·  nominal Es/N0", fontsize=10,
                     color="#51697a")
            handles = [Line2D([0], [0], color=COLORS[v], label=LABELS[v],
                              ls="--" if v == "continuous" else "-", lw=2) for v in displayed]
            fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.067, .862), ncol=len(handles),
                       frameon=False)
            fig.text(.075, .036, "Same test images and paired channel draws across Q and rate. Pilots are "
                     "reported separately in the CSV.", fontsize=9, color="#51697a")
            fig.subplots_adjust(left=.095, right=.978, top=.760, bottom=.135, hspace=.41, wspace=.19)
            fig.savefig(figure_dir / f"v913_{mode}_{suffix}.png", dpi=155, facecolor=fig.get_facecolor())
            plt.close(fig)
            plot_by_snr(plt, key, figure_dir / "by_snr", mode, metric_spec, cs, snrs, displayed, handles, heading)
