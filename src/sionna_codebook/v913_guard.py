"""Increase seed precision without changing the certificate multiplier or audit panel."""

from pathlib import Path
import numpy as np

from lab_data import certificate, digest
from v76_io import read, write
from v89_online import average_samples, decode_sample, encode_sample, qualify_seeds
from v913_protocol import THRESHOLDS


EXTENSION_ROLES = ("prior", "calibration", "tune")


def extension_indices(roles):
    extra = [i for name in EXTENSION_ROLES for i in roles[name]]
    guard = roles["guard"] + extra
    reserve = set(roles["confirm"]) | set(roles["audit"])
    if (len(roles["guard"]) != 750 or len(guard) != 2750 or len(set(guard)) != len(guard)
            or set(guard) & reserve):
        raise ValueError("Expected 2,750 distinct guard images disjoint from online and independent audit images")
    return extra


def concatenate_guard(base, extension):
    ids = base["ids"] + extension["ids"]
    if len(ids) != len(set(ids)):
        raise ValueError("The seed certificate contains duplicate images")
    # Keep the larger measured latency bound when pooling the two image panels.
    latency = max((base, extension), key=lambda s: s["latency"] + 3.2 * s["latency_sem"])
    return dict(base, ids=ids, values=np.concatenate((base["values"], extension["values"])),
                cqi=np.concatenate((base["cqi"], extension["cqi"])), token=digest([base["token"], extension["token"]]),
                latency=latency["latency"], latency_sem=latency["latency_sem"])


def measured_guards(backend, snr, output, stop):
    path = Path(output) / "guard" / f"snr{snr:g}"
    if stop():
        raise KeyboardInterrupt("Stopped before measuring the seed")
    base = qualify_seeds(backend, snr, path / "original_750.json")
    extra = extension_indices(backend.roles)
    settings = dict(model=backend.selected, snr=snr, ids=[backend.ids[i] for i in extra],
                    seed=backend.args.seed, draws=backend.args.guard_draws)
    expanded = {}
    for context, actions in base.items():
        expanded[context] = {}
        for key, original in actions.items():
            location = path / "extension" / context / (key + ".json")
            if location.is_file():
                saved = read(location)
                if saved["settings"] != settings:
                    raise ValueError(f"Guard extension metadata changed: {location}")
                added = decode_sample(saved["sample"])
            else:
                panels = []
                for draw in range(backend.args.guard_draws):
                    if stop():
                        raise KeyboardInterrupt("Stopped during guard extension")
                    sample = backend.measure(context, key, "guard_extension", extra,
                        ["v913 guard extension", backend.args.seed, snr, context, draw],
                        meta=dict(purpose="additional_unique_images_for_original_max_R_guard",
                                  guard_draw=draw, uses_audit_images=False))
                    if tuple(sample["ids"]) != tuple(settings["ids"]):
                        raise RuntimeError("Guard image identity changed")
                    panels.append(sample)
                added = average_samples(panels)
                write(dict(settings=settings, sample=encode_sample(added)), location)
            expanded[context][key] = concatenate_guard(original, added)
    return base, expanded


def guard_records(snr, base, expanded):
    rows = []
    for label, panels in (("original_750", base), ("expanded_2750", expanded)):
        for context, actions in panels.items():
            for key, sample in actions.items():
                cert = certificate(sample, THRESHOLDS, 3.2)
                rows.append(dict(snr=snr, panel=label, context=context, action=key,
                    n=cert["n"], beta=cert["beta"], psnr_mean=cert["mean"][0], acc_mean=cert["mean"][1],
                    psnr_lower=cert["lower"][0], acc_lower=cert["lower"][1],
                    latency_upper_ms=cert["latency_upper"], passed=cert["passed"], required_seed=key=="c48_quality"))
    return rows
