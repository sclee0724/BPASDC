"""Paired static evaluation on canonical CIFAR-100 test images."""

from itertools import product
from pathlib import Path

import numpy as np

from v76_io import file_sha, read, write
from v80_common import csvout, immutable
from v89_online import Ledger
from v912_backend import LATENCY_SCOPE


BASELINES = (("source_continuous", "continuous"), ("source_qam_app", "qam_app"))
TUNED = (("tuned_qam_app", "qam_app"), ("tuned_qam_neural", "qam_neural"))


def csv_values(value, cast):
    return [cast(item) for item in (value.split(",") if isinstance(value, str) else value)]


def clustered_moments(panels):
    by_image = np.asarray(panels).mean(axis=0)
    n = len(by_image)
    return float(by_image.mean()), float(by_image.std(ddof=1) / np.sqrt(n)) if n > 1 else None


def evaluate_static(backend, args, output, checkpoint=None, stop=lambda: False, variants=None, *, reuse_from=None):
    """Run fresh static queries independently of all controller image roles."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint).resolve() if checkpoint is not None else None
    seeds = int(getattr(args, "eval_seed", 912910))
    images, draws = int(args.eval_images), int(args.eval_draws)
    cs = sorted(set(csv_values(args.eval_cs, int)))
    snrs = sorted(set(csv_values(args.snrs, float)))
    modes = list(dict.fromkeys(csv_values(args.eval_modes, str)))
    if not cs or any(c < 6 or c > 48 for c in cs) or not snrs or any(not -10 <= s <= 30 for s in snrs):
        raise ValueError("Static evaluation requires valid BPASDC channel counts and nominal Es/N0 values")
    if not modes or set(modes) - {"quality", "balanced", "slim"} or draws < 1:
        raise ValueError("Static evaluation requires supported decoder modes and at least one draw")

    if variants is None:
        variants = [(*row, None) for row in BASELINES]
        if checkpoint is not None:
            variants += [(*row, checkpoint) for row in TUNED]
    test_ids = backend.prepare_test(images, seeds)
    cohort = "random CPU smoke holdout" if backend.smoke else "canonical CIFAR-100 test"
    settings = dict(
        source_kind=backend.kind, cohorts=cohort, test_used_by_selection=False,
        image_ids=test_ids, eval_seed=seeds, draws=draws, cs=cs, snrs=snrs, modes=modes,
        channels=["awgn", "rayleigh"], variants=[name for name, _, _ in variants],
        source_model_digest=backend.source_model_digest, classifier_digest=backend.classifier_digest,
        selected_checkpoint_sha256=file_sha(checkpoint) if checkpoint is not None else None,
        radio_config=backend.radio_config, precision=backend.args.precision, fec="none", snr_definition="Es/N0",
        latency_scope=LATENCY_SCOPE,
        pairing="Each cell uses the same image IDs, per-image channel/noise, and pilots across variants and R",
        image_uncertainty="Standard error across unique images after averaging repeated draws",
    )
    immutable(output / "static_settings.json", settings)
    immutable(output / "static_test_images.json", test_ids)
    reuse_settings = []
    reuse_roots = [reuse_from] if isinstance(reuse_from, (str, Path)) else (reuse_from or [])
    for root in reuse_roots:
        root = Path(root).resolve()
        if (root / "static_settings.json").is_file():
            saved = read(root / "static_settings.json")
            grid_fields = {"cs", "snrs", "modes"}
            if all(saved.get(k) == v for k, v in settings.items() if k not in grid_fields):
                reuse_settings.append((root, saved))
    rows = []
    indices = list(range(images))
    original_variant, original_weights, ledger = backend.variant, backend.checkpoint, backend.ledger
    backend.ledger = Ledger(output)
    try:
        for name, mode_variant, weights in variants:
            backend.set_variant(mode_variant, checkpoint=weights)
            for channel, snr, mode, c in product(("awgn", "rayleigh"), snrs, modes, cs):
                if stop():
                    raise KeyboardInterrupt("Stopped before the next static point")
                context, key = f"{channel}{snr:g}", f"c{c}_{mode}"
                relative_path = Path("cells") / name / context / f"{key}.json"
                path = output / relative_path
                cached_path = path
                if not path.is_file():
                    for root, saved in reuse_settings:
                        candidate = root / relative_path
                        if (snr in saved["snrs"] and mode in saved["modes"]
                                and c in saved["cs"] and candidate.is_file()):
                            cached_path = candidate
                            break
                if cached_path.is_file():
                    row = read(cached_path)
                    expected = dict(variant=name, channel=channel, snr_esn0_db=snr, decoder_mode=mode, c=c,
                                    test_images=images, channel_draws=draws, model_digest=backend.selected)
                    if any(row.get(k) != v for k, v in expected.items()):
                        raise ValueError(f"Static point differs from the requested evaluation: {cached_path}")
                    if cached_path != path:
                        row["reused_from"] = str(cached_path.resolve())
                        write(row, path)
                else:
                    panels = [
                        backend.measure(context, key, "test", indices, ["v912 static", seeds, context, draw],
                                        meta=dict(purpose="static_test_ONLY", study_variant=name, policy_input=False))
                        for draw in range(draws)
                    ]
                    row = summarize_point(name, channel, snr, mode, c, panels, backend.selected)
                    write(row, path)
                    print("V912_STATIC_POINT", name, context, key,
                          f"PSNR={row['psnr_db']:.3f} Acc={100*row['accuracy']:.2f}% BER={row['ber']}", flush=True)
                rows.append(row)
            backend.verify_frozen()
    finally:
        backend.ledger = ledger
        backend.set_variant(original_variant, checkpoint=original_weights)
    csvout(rows, output / "v912_static_results.csv")
    if reuse_from is not None:
        print("V913_STATIC_REUSE", {"output": str(output), "reused": sum("reused_from" in row for row in rows),
                                    "total": len(rows)}, flush=True)
    if not getattr(args, "no_figures", False):
        plot_static(rows, output / "figures", measured=not backend.smoke)
    return rows


def summarize_point(variant, channel, snr, mode, c, panels, model_digest):
    if any(p["ids"] != panels[0]["ids"] for p in panels):
        raise ValueError("Static draws must reuse the same unique image IDs")
    psnr, psnr_sem = clustered_moments([p["values"][:, 0] for p in panels])
    acc, acc_sem = clustered_moments([p["values"][:, 1] for p in panels])
    row = dict(
        variant=variant, channel=channel, snr_esn0_db=snr, decoder_mode=mode, c=c,
        test_images=len(panels[0]["ids"]), channel_draws=len(panels), model_digest=model_digest,
        psnr_db=psnr, psnr_image_sem=psnr_sem, accuracy=acc, accuracy_image_sem=acc_sem,
        latency_ms=float(np.mean([p["latency"] for p in panels])),
    )
    for key in ("nominal_rate", "rate_with_pilots", "data_symbols_per_image", "pilot_symbols_per_image",
                "total_symbols_per_image", "payload_bits_per_image", "bits_per_symbol"):
        row[key] = panels[0][key]
    for metric in ("ber", "ser", "transmit_power"):
        row[metric], row[metric + "_image_sem"] = (
            clustered_moments([p[metric] for p in panels]) if panels[0][metric] is not None else (None, None)
        )
    # Actual average source symbol energy relative to the same nominal N0,
    # evaluated before fading and equalization. V76 normalizes to unit energy.
    power = row["transmit_power"] if row["transmit_power"] is not None else 1.
    row["mean_tx_esn0_before_fading_db"] = snr + 10 * float(np.log10(power))
    return row


def plot_static(rows, output, *, measured):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    labels = {
        "source_continuous": ("Source continuous", "#456178", "--"),
        "source_qam_app": ("Source QAM / APP", "#b45739", ":"),
        "tuned_qam_app": ("Tuned QAM / APP", "#7160a1", "-."),
        "tuned_qam_neural": ("Tuned QAM / neural", "#12786f", "-"),
    }
    metrics = (("psnr_db", "PSNR (dB)", 1), ("accuracy", "Accuracy (%)", 100), ("ber", "Uncoded BER (%)", 100))
    output.mkdir(parents=True, exist_ok=True)
    snrs = sorted({r["snr_esn0_db"] for r in rows})
    variants = {r["variant"] for r in rows}
    handles = [Line2D([0], [0], label=label, color=color, ls=style, marker="o", ms=3)
               for key, (label, color, style) in labels.items() if key in variants]

    for channel, mode in sorted({(r["channel"], r["decoder_mode"]) for r in rows}):
        fig, axes = plt.subplots(3, len(snrs), figsize=(max(7, 3.7 * len(snrs)), 7.7),
                                 squeeze=False, sharex=True, sharey="row")
        fig.patch.set_facecolor("#fbfcfd")
        for col, snr in enumerate(snrs):
            block = [r for r in rows if (r["channel"], r["decoder_mode"], r["snr_esn0_db"]) == (channel, mode, snr)]
            axes[0, col].set_title(f"{snr:g} dB Es/N0", weight="bold")
            for ax, (metric, label, scale) in zip(axes[:, col], metrics):
                for key, (_, color, style) in labels.items():
                    line = sorted((r for r in block if r["variant"] == key and r[metric] is not None),
                                  key=lambda r: r["nominal_rate"])
                    if line:
                        ax.plot([r["nominal_rate"] for r in line], [r[metric] * scale for r in line],
                                color=color, ls=style, marker="o", ms=3, lw=1.6)
                ax.grid(axis="y", color="#d3dde3", lw=.7)
                ax.spines[["top", "right"]].set_visible(False)
                if col == 0:
                    ax.set_ylabel(label)
            axes[-1, col].set_xlabel("Payload symbol ratio R = c/96")
        qam = next((2**int(r["bits_per_symbol"]) for r in rows if r["bits_per_symbol"]), None)
        source = "Canonical CIFAR-100 test" if measured else "CPU ENGINEERING SMOKE"
        channel_label = "Slow Rayleigh" if channel == "rayleigh" else "AWGN"
        fig.suptitle(f"{source}  ·  {channel_label}  ·  {mode}  ·  {qam}-QAM", weight="bold", fontsize=15)
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(.5, .94))
        fig.subplots_adjust(top=.855, bottom=.106, left=.095, right=.985, hspace=.13, wspace=.15)
        fig.text(.095, .030, "Equal image and noise draws across variants. BER counts payload bits before any FEC.", fontsize=9)
        for suffix in ("png", "svg"):
            fig.savefig(output / f"v912_static_{channel}_{mode}.{suffix}", dpi=155)
        plt.close(fig)
