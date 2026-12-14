"""Summarize and plot the two endpoint decisions on each shared control trace."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

from v76_io import read, write
from v80_common import csvout


def paired_report(output, make_figure=True):
    output = Path(output)
    settings = read(output / "settings.json")
    audit_draws = settings["args"]["audit_draws"]
    rows = []
    for path in sorted((output / "traces").glob("*/summary.json")):
        s = read(path)
        if "endpoint_comparison" not in s:
            continue
        baseline = s["recommendation"]
        pair = s.get("paired_endpoint", {})
        proposed = pair.get("recommendation") or dict(status=baseline["status"],r=None)
        p0, p1 = s["proposal"], pair.get("proposal",{})
        validation = pair.get("validation",{})
        n = 0
        operating = None
        if s["rounds"]:
            with path.with_name("rounds.csv").open(encoding="utf-8-sig",newline="") as f:
                tail = list(csv.DictReader(f))[-20:]
            operating = mean(float(r["query_r"]) for r in tail)
        if pair:
            if (not pair["both_candidates_locked_before_audit"] or not pair["no_retry_after_audit"]
                    or validation["audit_reads"] or validation["gp_updates"]):
                raise ValueError(f"Unexpected information flow in {path}")
            n = validation["validation_queries"]
            options = s["endpoint_comparison"]
            if n != options["draws"]*len(validation["checks"]) or n > options["draws"]*options["candidates"]:
                raise ValueError(f"Validation budget exceeded or inconsistent in {path}")
            for check in validation["checks"]:
                cert = check["certificate"]
                if cert["beta"] != 3.2 or cert["n"] != sum(validation["cohort_sizes"].values()):
                    raise ValueError(f"Unexpected terminal confirmation certificate in {path}")
            distinct = len({p["action"] for p in (p0,p1) if p["action"] is not None})
            if pair["physical_audit_calls"] != distinct:
                raise ValueError(f"Audit request count disagrees with frozen actions in {path}")
            if p0["r"] is not None and p1["r"] > p0["r"] + 1e-12:
                raise ValueError(f"Proposed rule increased the candidate rate in {path}")
        for rec in (baseline,proposed):
            cert = rec.get("certificate")
            if cert and (cert["beta"] != 3.2 or cert.get("accuracy_beta",3.2) != 3.2 or cert["n"] != 1250):
                raise ValueError(f"Unexpected independent audit criteria in {path}")
        lower = lambda r: (r.get("certificate") or {}).get("lower",[None,None])[1]
        rows.append(dict(trace_id=s["trace_id"],snr=s["snr"],scenario=s["scenario"],method=s["method"],
                         replicate=s["replicate"],threshold_accuracy=s["thresholds"][1],status=s["status"],
                         control_rounds=s["rounds"],control_violations=s["violations"],operating_R=operating,
                         baseline_action=p0.get("action"),baseline_candidate_R=p0.get("r"),
                         baseline_audit_status=baseline["status"],baseline_audit_acc_lower=lower(baseline),
                         baseline_recommended_R=baseline.get("r"),new_action=p1.get("action"),
                         new_candidate_R=p1.get("r"),new_audit_status=proposed["status"],
                         new_audit_acc_lower=lower(proposed),new_recommended_R=proposed.get("r"),
                         selection_reason=pair.get("selection_reason"),validation_queries=n,
                         validation_images=n*sum(validation.get("cohort_sizes",{}).values()),
                         validation_violations=validation.get("validation_raw_violations",0),
                         baseline_completion_queries=s.get("completion_queries",0),
                         physical_audit_draw_calls=pair.get("physical_audit_calls",0)*audit_draws,
                         shared_audit=pair.get("shared_audit",False)))
    if not rows:
        return
    csvout(rows,output/"paired_endpoints.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[row["snr"],row["scenario"],row["method"]].append(row)
    table = []
    for (snr,scenario,method), group in sorted(groups.items()):
        completed = [r for r in group if r["status"]=="completed"]
        pass_base = [r for r in completed if r["baseline_audit_status"]=="certified_lower_r"]
        pass_new = [r for r in completed if r["new_audit_status"]=="certified_lower_r"]
        paired_pass = [r for r in completed if r in pass_base and r in pass_new]
        def average(group,field):
            return mean(r[field] for r in group) if group else None
        table.append(dict(snr=snr,scenario=scenario,method=method,planned=len(group),completed=len(completed),
                          guard_infeasible=sum(r["status"]=="guard_infeasible" for r in group),
                          operating_R=average(completed,"operating_R"),
                          baseline_lower_R_pass=len(pass_base),new_lower_R_pass=len(pass_new),
                          baseline_any_pass=sum(r["baseline_audit_status"].startswith("certified_") for r in completed),
                          new_any_pass=sum(r["new_audit_status"].startswith("certified_") for r in completed),
                          baseline_R_among_lower_R_passes=average(pass_base,"baseline_recommended_R"),
                          new_R_among_lower_R_passes=average(pass_new,"new_recommended_R"),
                          both_pass=len(paired_pass),
                          same_run_successfully_lowered=sum(r["new_recommended_R"]<r["baseline_recommended_R"] for r in paired_pass),
                          new_only_pass=sum(r not in pass_base for r in pass_new),
                          baseline_only_pass=sum(r not in pass_new for r in pass_base),
                          validation_queries=sum(r["validation_queries"] for r in completed),
                          validation_images=sum(r["validation_images"] for r in completed),
                          validation_violations=sum(r["validation_violations"] for r in completed)))
    csvout(table,output/"endpoint_comparison.csv")
    write(dict(scope="Single control trajectory per pair. The endpoint-only comparison is conditioned on the observed both28 controller.",
               validation="Fresh repeat inference on fixed confirm+tune images; unique n does not multiply across draws.",
               independent_audit="One locked candidate per protocol. Identical actions share a physical audit. No proposal after audit.",
               baseline="Original V906 local24 endpoint.",
               new="Lowest shortlisted rate that passes pre-audit validation, if strictly smaller than baseline proposal.",
               source_kind=settings["execution"]),output/"endpoint_comparison_protocol.json")
    if make_figure:
        render(output, groups, settings)


def render(output, groups, settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out = output/"figures"
    out.mkdir(exist_ok=True)
    fixture = settings["execution"] != "actual_neural_per_query"
    for (snr,scenario,method), group in sorted(groups.items()):
        trials = sorted((r for r in group if r["status"]=="completed"), key=lambda r:r["replicate"])
        if not trials:
            continue
        fig,(rates,acc) = plt.subplots(1,2,figsize=(10.6,4.9))
        fig.subplots_adjust(left=.09,right=.965,top=.78,bottom=.24,wspace=.31)
        fig.suptitle(f"Acc 79% | {snr:g} dB | {scenario.replace('_',' ')} | {method.replace('_',' ')}",
                     fontsize=14,weight="bold",y=.95)
        fig.text(.5,.864,"Shared both28 trajectory | independent audit beta = 3.2",ha="center",fontsize=9)
        colors = {"baseline":"#2e6394","new":"#c26825"}
        for x,r in enumerate(trials):
            rates.scatter(x,r["operating_R"],s=43,color="#526675",marker="o",facecolors="white",zorder=4)
            for arm,dx in (("baseline",-.23),("new",.23)):
                a = r[arm+"_candidate_R"]
                l = r[arm+"_audit_acc_lower"]
                passed = r[arm+"_audit_status"].startswith("certified_")
                marker = "D" if passed else "x"
                if a is not None:
                    rates.plot([x,x+dx],[r["operating_R"],a],color=colors[arm],lw=1,alpha=.44)
                    rates.scatter(x+dx,a,color=colors[arm],marker=marker,s=42,zorder=5)
                if l is not None:
                    acc.scatter(x+dx,100*l,color=colors[arm],marker=marker,s=42,zorder=5)
        for ax in (rates,acc):
            ax.set_xticks(range(len(trials)),[str(r["replicate"]+1) for r in trials])
            ax.set_xlabel("Paired replicate")
            ax.grid(axis="y",alpha=.18)
            ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
        rates.set_ylabel("R")
        rates.set_title("Operating R and final candidates",fontsize=11)
        acc.set_ylabel("Accuracy lower bound (%)")
        acc.set_title("Independent audit",fontsize=11)
        acc.axhline(79.,ls="--",color="#9e4452",lw=1)
        fig.legend(handles=[
            Line2D([],[],ls="",marker="o",markerfacecolor="white",color="#526675",label="Operating R"),
            Line2D([],[],ls="",marker="D",color=colors["baseline"],label="V906 proposal"),
            Line2D([],[],ls="",marker="D",color=colors["new"],label="V907 proposal"),
            Line2D([],[],ls="",marker="D",color="#526675",label="Audit passed"),
            Line2D([],[],ls="",marker="x",color="#526675",label="Audit failed"),
        ],loc="lower center",bbox_to_anchor=(.5,.045),ncol=5,frameon=False,fontsize=8.5)
        if fixture:
            fig.text(.5,.016,"ANALYTIC ENGINEERING FIXTURE — NOT H200 RESULTS",ha="center",fontsize=8)
        stem = f"v907_endpoints_{snr:g}dB_{scenario}_{method}"
        for suffix in ("png","svg"):
            fig.savefig(out/f"{stem}.{suffix}",dpi=160,facecolor="white")
        plt.close(fig)
