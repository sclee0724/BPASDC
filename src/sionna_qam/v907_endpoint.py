"""Terminal validation of previously observed actions; no BO or audit feedback."""

import numpy as np

from v80_policy import bounds
from v85_recovery import panel_certificate


def shortlist(controller, options):
    """Use current-epoch observations and the existing both28 eligibility."""
    snapshot = bounds(controller.gp, controller.store, controller.thresholds, controller.n,
                      controller.guard, controller.candidate, expansion=False)
    candidates = []
    for index, key in enumerate(snapshot["keys"]):
        panels = controller.panels.get(key, {})
        c = round(float(snapshot["rates"][index]) * 96)
        if not panels or c == 48 or key in controller.blocked:
            continue
        empirical = controller._qualified(key)
        gp_safe = bool(snapshot["gp_safe"][index])
        if not (empirical or gp_safe):
            continue
        mean_acc = float(np.mean([sample["values"][:, 1].mean() for sample in panels.values()]))
        candidates.append(dict(action=key, c=c, gp_safe=gp_safe, empirical=empirical,
                               online_panels=len(panels), online_mean_accuracy=mean_acc))
    if not candidates:
        return []
    center = next((v for v in candidates if v["action"] == controller.center_key), None)
    anchor = center["c"] if center else min(v["c"] for v in candidates)
    candidates = [v for v in candidates if v["c"] <= anchor + options["radius_c"]]
    candidates.sort(key=lambda v:(v["c"],-v["online_mean_accuracy"],-v["online_panels"],v["action"]))
    # Prefer coverage across payload sizes before spending budget on a second mode at the same R.
    first, later, visited = [], [], set()
    for item in candidates:
        target = later if item["c"] in visited else first
        target.append(item)
        visited.add(item["c"])
    return sorted((first + later)[:options["candidates"]],key=lambda v:v["c"])


def cohort_mean_pass(values, latency, thresholds):
    psnr, accuracy = values.mean(axis=0)
    return bool(psnr >= thresholds[0] and accuracy >= thresholds[1] and latency <= thresholds[2])


def validate_candidates(candidates, thresholds, epoch, view, job, context, stop):
    if view.audit_reads:
        raise RuntimeError("Pre-audit validation requires an unread audit")
    options = job["endpoint_comparison"]
    roles = {role:list(view.roles[role]) for role in ("confirm","tune")}
    indices = roles["confirm"] + roles["tune"]
    if (not all(roles.values()) or len(indices) != len(set(indices))
            or set(indices).intersection(view.roles["audit"])):
        raise RuntimeError("Validation requires unique non-audit images")
    ids = tuple(view.ids[i] for i in indices)
    if len(ids) != len(set(ids)):
        raise RuntimeError("Validation cohort image ID duplicates")
    result = dict(shortlist=candidates, checks=[], selected=None, safety_epoch=epoch,
                  cohort_sizes={k:len(v) for k,v in roles.items()},
                  draws_per_candidate=options["draws"], gp_updates=0, audit_reads=0,
                  validation_queries=0, validation_raw_violations=0)
    cut = len(roles["confirm"])
    for candidate in candidates:
        key = candidate["action"]
        panels, draw_records = {}, []
        for draw in range(options["draws"]):
            if stop():
                raise KeyboardInterrupt("Stopped during terminal-only validation")
            sample = view.backend.measure(context,key,"endpoint_validation",indices,
                view.pair + ["v907 endpoint validation",draw],
                meta=dict(purpose="terminal_pre_audit_not_GP", method=job["method"],
                          scenario=job["scenario"], replicate=job["replicate"], draw=draw,
                          policy_input=False, uses_audit_images=False))
            if tuple(sample["ids"]) != ids or sample["token"] in panels:
                raise RuntimeError("Invalid terminal validation alignment")
            panels[sample["token"]] = sample
            raw_pass = cohort_mean_pass(sample["values"], sample["latency"], thresholds)
            draw_records.append(dict(draw=draw, token=sample["token"], seed=sample["randomness_seed"],
                                     mean=sample["values"].mean(axis=0).tolist(),
                                     latency=sample["latency"], raw_violation=not raw_pass))
            result["validation_queries"] += 1
            result["validation_raw_violations"] += int(not raw_pass)
        cert = panel_certificate(panels,thresholds,3.2)
        values = np.mean([s["values"] for s in panels.values()],axis=0)
        strata = {"confirm":values[:cut],"tune":values[cut:]}
        cohorts = {role:dict(n=len(arr), mean=arr.mean(axis=0).tolist(),
                            raw_mean_pass=cohort_mean_pass(arr,cert["mean"][2],thresholds))
                   for role,arr in strata.items()}
        admitted = bool(cert["passed"] and all(v["raw_mean_pass"] for v in cohorts.values()))
        check = dict(candidate, certificate=cert, cohorts=cohorts, physical_draws=draw_records,
                     candidate_qualifies=admitted)
        result["checks"].append(check)
        if admitted:
            result["selected"] = dict(action=key,r=candidate["c"]/96,beta=3.2,
                selection_beta=3.2,audit_beta=3.2, empirical_certificate=cert,
                safety_epoch=epoch, eligibility="V907 confirm+tune fresh terminal validation",
                final_independent_audit_pending=True)
            break
    if view.audit_reads:
        raise RuntimeError("Validation must not access the independent audit")
    return result


def freeze_comparison(original, validation):
    """Choose a strictly smaller revalidated candidate, otherwise use original."""
    candidate = validation["selected"]
    if candidate is None:
        return dict(original), "fallback_no_validation_pass"
    if original["r"] is not None and candidate["r"] >= original["r"] - 1e-12:
        return dict(original), "fallback_no_smaller_rate"
    return dict(candidate), "promoted_fresh_validated_lower_rate"


def audit_proposal(view, context, proposal, thresholds):
    if proposal["action"] is None:
        return dict(status="abstain_no_proposal", action=None, r=None, audit_accessed=False)
    cert = view.audit(context, proposal["action"], thresholds)
    if not cert["passed"]:
        status = "abstain_audit_failed"
    else:
        status = "certified_lower_r" if proposal["r"] < .5 - 1e-12 else "certified_guard_only"
    return dict(status=status,action=proposal["action"] if cert["passed"] else None,
                r=proposal["r"] if cert["passed"] else None,certificate=cert,
                audit_accessed=True,audit_queries=1,alternative_candidate_after_audit=False)


def audit_pair(view, context, thresholds, original, validation):
    if view.audit_reads:
        raise RuntimeError("Both endpoints must be locked before the audit")
    improved, reason = freeze_comparison(original,validation)
    # With the same action, one physical audit gives both policies identical evidence.
    baseline = audit_proposal(view,context,original,thresholds)
    shared = original["action"] is not None and original["action"] == improved["action"]
    result = dict(baseline) if shared else audit_proposal(view,context,improved,thresholds)
    return baseline, dict(proposal=improved,recommendation=result,selection_reason=reason,
        both_candidates_locked_before_audit=True,no_retry_after_audit=True,shared_audit=shared,
        physical_audit_calls=view.audit_reads,validation=validation)
