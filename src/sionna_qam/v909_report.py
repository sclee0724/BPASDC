"""Keep online beta effects separate from posthoc fixed-candidate audit effects."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

from v76_io import fingerprint, read, write
from v80_common import csvout
from v908_audit_report import score_trace
from v909_matrix import BASELINE, BETAS, case_id


def average(rows,key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return mean(values) if values else None


def compare_candidates(case, base):
    if case.keys() != base.keys():
        raise ValueError("Operating cases have different paired trial IDs")
    matched = [(base[k],case[k]) for k in sorted(base)]
    valid = [(b,c) for b,c in matched if b["status"]=="completed" and c["status"]=="completed"]
    gained = sum(c["lower_R_pass"] and not b["lower_R_pass"] for b,c in valid)
    lost = sum(b["lower_R_pass"] and not c["lower_R_pass"] for b,c in valid)
    joint = [(b,c) for b,c in valid if b["lower_R_pass"] and c["lower_R_pass"]]
    shifts = [c["recommended_R"]-b["recommended_R"] for b,c in joint]
    violation_fields = ("control_violations","validation_violations","control_psnr_violations",
                        "control_accuracy_violations","control_latency_violations")
    raw_increases = sum(any(c[k]>b[k] for k in violation_fields) for b,c in valid)
    complete = len(valid)==len(matched)
    moved_up = sum(x>1e-12 for x in shifts)
    moved_down = sum(x < -1e-12 for x in shifts)
    eligible = (complete and raw_increases==0 and lost==0 and moved_up==0 and (gained>0 or moved_down>0))
    return dict(planned_pairs=len(matched),completed_pairs=len(valid),new_lower_R_passes=gained,
                lost_lower_R_passes=lost,both_lower_R_pass=len(joint),
                jointly_passed_R_delta=mean(shifts) if shifts else None,
                jointly_passed_R_increases=moved_up,jointly_passed_R_decreases=moved_down,
                pairs_with_more_raw_violations=raw_increases,
                paired_operating_R_delta=mean(c["operating_R"]-b["operating_R"] for b,c in valid) if valid else None,
                shortlist_for_followup=eligible)


def matrix_report(output, make_figure=True):
    output = Path(output)
    settings = read(output/"settings.json")
    expected = {fingerprint(job)[:16]: job for job in read(output/"plan.json")}
    traces = {p.parent.name:(p,read(p)) for p in (output/"traces").glob("*/summary.json")}
    if traces.keys() != expected.keys():
        raise ValueError("Finish all planned online beta cases before producing the V909 report")
    grouped = defaultdict(list)
    control = defaultdict(dict)
    paths = defaultdict(list)
    paired_streams = {}
    detail = []
    for trace_id,(path,s) in sorted(traces.items()):
        case = s["beta_case"]
        if trace_id != s["trace_id"] or case != case_id(s["online_psnr_beta"],s["online_acc_beta"]):
            raise ValueError(f"Unmatched operating beta identity: {path}")
        trace = []
        if s["rounds"]:
            with path.with_name("rounds.csv").open(encoding="utf-8-sig",newline="") as f:
                trace = list(csv.DictReader(f))
        if len(trace)!=s["rounds"]:
            raise ValueError(f"Round count disagrees with summary: {trace_id}")
        raw = [tuple(r[f] for f in ("round","randomness_key","context_for_audit_only")) for r in trace]
        matched_key = (s["snr"],s["scenario"],s["method"],s["replicate"])
        if raw:
            old = paired_streams.setdefault(matched_key,raw)
            n = min(len(old),len(raw))
            if raw[:n] != old[:n]:
                raise ValueError(f"Channel streams are not paired: {matched_key}")
        paths[s["snr"],s["scenario"],s["method"],case].append([float(r["query_r"]) for r in trace])
        meta = dict(beta_case=case,online_psnr_beta=s["online_psnr_beta"],online_acc_beta=s["online_acc_beta"],
                    operating_R=mean(float(r["query_r"]) for r in trace[-20:]) if trace else None,
                    validation_violations=s.get("paired_endpoint",{}).get("validation",{}).get("validation_raw_violations",0))
        for metric in ("psnr","accuracy","latency"):
            meta[f"control_{metric}_violations"] = sum(r[f"{metric}_violation"]=="True" for r in trace)
        for psnr in BETAS:
            for item in score_trace(s,psnr_beta=psnr,thresholds=expected[trace_id]["thresholds"]):
                row = dict(item,**meta)
                grouped[s["snr"],s["scenario"],s["method"],case,item["endpoint"],psnr,item["acc_beta"]].append(row)
                detail.append(row)
                if psnr == 3.2 and item["acc_beta"] == 3.2 and item["endpoint"] == "v907":
                    control[s["snr"],s["scenario"],s["method"],case][s["replicate"]] = row
    csvout(detail,output/"audit_factorial_trials.csv")
    rollup = []
    for (snr,scenario,method,case,endpoint,psnr,acc),rows in sorted(grouped.items()):
        audited = [r for r in rows if r["audited"]]
        certified = [r for r in audited if r["lower_R_pass"]]
        rollup.append(dict(snr=snr,scenario=scenario,method=method,beta_case=case,endpoint=endpoint,
                           online_psnr_beta=rows[0]["online_psnr_beta"],online_acc_beta=rows[0]["online_acc_beta"],
                           audit_psnr_beta=psnr,audit_acc_beta=acc,audit_latency_beta=3.2,
                           planned=len(rows),started=sum(r["rounds"]>0 for r in rows),audited=len(audited),
                           guard_infeasible=sum(r["status"]=="guard_infeasible" for r in rows),
                           audit_passes=sum(r["audit_pass"] for r in audited),lower_R_passes=len(certified),
                           lower_R_pass_fraction=len(certified)/len(rows),
                           guard_only_passes=sum(r["outcome"]=="certified_guard_only" for r in audited),
                           psnr_failures=sum(not r["psnr_pass"] for r in audited),
                           acc_failures=sum(not r["acc_pass"] for r in audited),
                           latency_failures=sum(not r["latency_pass"] for r in audited),
                           mean_operating_R=average(rows,"operating_R"), mean_frozen_R=average(audited,"frozen_R"),
                           mean_certified_R=average(certified,"recommended_R"),
                           control_violations=sum(r["control_violations"] or 0 for r in rows),
                           control_psnr_violations=sum(r["control_psnr_violations"] for r in rows),
                           control_accuracy_violations=sum(r["control_accuracy_violations"] for r in rows),
                           control_latency_violations=sum(r["control_latency_violations"] for r in rows),
                           preaudit_validation_violations=sum(r["validation_violations"] for r in rows)))
    csvout(rollup,output/"audit_factorial_comparison.csv")

    base_name = case_id(*BASELINE)
    decisions = []
    for (snr,scenario,method,case),trials in sorted(control.items()):
        base = control[snr,scenario,method,base_name]
        stats = compare_candidates(trials,base)
        decisions.append(dict(snr=snr,scenario=scenario,method=method,beta_case=case,baseline=base_name,
                              audit_psnr_beta=3.2,audit_acc_beta=3.2,**stats))
    csvout(decisions,output/"strict_paired_screen.csv")
    write(dict(scope="Exploratory matched comparison; no selection after accessing an audit",
               strict_primary_audit=[3.2,3.2,3.2],baseline=base_name,
               psnr_acc_audit_sweep_does_not_change_frozen_candidates=True,physical_extra_sweep_requests=0,
               shortlist_rule="All pairs completed, no lost lower-R passes, no larger jointly certified R, no increase in raw violations per pair, and a gain in passes or jointly certified R.",
               recommendation="Retest shortlisted settings on independent data before claiming an improvement.",
               execution=settings["execution"]),output/"matrix_protocol.json")
    if make_figure:
        render(output,rollup,base_name,settings,paths)
    return rollup


def render(output, rollup, base_name, settings, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figdir = output/"figures"
    figdir.mkdir(exist_ok=True)
    primary = [r for r in rollup if r["endpoint"]=="v907"]
    strict = [r for r in primary if r["audit_psnr_beta"]==r["audit_acc_beta"]==3.2]
    for scenario,method in sorted({(r["scenario"],r["method"]) for r in strict}):
        block = [r for r in strict if (r["scenario"],r["method"])==(scenario,method)]
        snrs = sorted({r["snr"] for r in block})
        cases = sorted({r["beta_case"] for r in block},reverse=True)
        lookup = {(r["beta_case"],r["snr"]):r for r in block}
        fixture = settings["execution"]!="actual_neural_per_query"
        fig,axs = plt.subplots(1,3,figsize=(12.9,5.1),squeeze=False)
        panels = [("mean_operating_R","Mean operating R","Blues_r"),
                  ("lower_R_pass_fraction","Strict lower-R passes / planned","Greens"),
                  ("mean_certified_R","Mean of certified small R","Blues_r")]
        for ix,(metric,title,palette) in enumerate(panels):
            ax = axs[0,ix]
            data=np.full((len(cases),len(snrs)),np.nan)
            for i,case in enumerate(cases):
                for j,snr in enumerate(snrs):
                    row=lookup.get((case,snr))
                    if row is not None and row["started"] and row[metric] is not None:
                        data[i,j]=row[metric]
            cmap=plt.get_cmap(palette).copy()
            cmap.set_bad("#e6eaee")
            ax.imshow(data,aspect="auto",cmap=cmap,vmin=0 if ix==1 else .05,vmax=1 if ix==1 else .5)
            ax.set_title(title,fontsize=11,weight="bold")
            ax.set_xticks(range(len(snrs)),[f"{s:g} dB" for s in snrs])
            ax.set_yticks(range(len(cases)),[f"{c} *" if c==base_name else c for c in cases] if ix==0 else [])
            for i,case in enumerate(cases):
                for j,snr in enumerate(snrs):
                    r = lookup.get((case,snr))
                    if not r or not r["started"]:
                        label="No start"
                    elif ix==1 and not r["audited"]:
                        label="No audit"
                    elif ix==1:
                        label=f'{r["lower_R_passes"]}/{r["planned"]}'
                    else:
                        label=f'{r[metric]:.3f}' if r[metric] is not None else "—"
                    dark = (data[i,j]>.65) if ix==1 else (data[i,j]<.21)
                    ax.text(j,i,label,ha="center",va="center",fontsize=9,color="white" if dark else "#182a42")
            for spine in ax.spines.values():spine.set_visible(False)
        fig.suptitle(f"Acc 79% | online PSNR and Acc beta grid | {scenario.replace('_',' ')} | {method.replace('_',' ')}",
                     fontsize=15,weight="bold",y=.956)
        fig.text(.5,.065,"* V908 baseline (PSNR 3.2, Acc 2.8). Strict audit 3.2 / 3.2. No start means zero online rounds.",
                 ha="center",fontsize=9,color="#465c72")
        if fixture:fig.text(.5,.024,"ANALYTIC ENGINEERING FIXTURE",ha="center",fontsize=8)
        fig.subplots_adjust(left=.105,right=.98,top=.79,bottom=.15,wspace=.16)
        save(fig,figdir/f"v909_online_snr_grid_{scenario}_{method}")

        fig,axes=plt.subplots(1,len(snrs),figsize=(max(5,len(snrs)*3.8),4.5),squeeze=False)
        for j,snr in enumerate(snrs):
            ax=axes[0,j]
            audit={(r["audit_psnr_beta"],r["audit_acc_beta"]):r for r in primary
                   if (r["scenario"],r["method"],r["snr"],r["beta_case"])==(scenario,method,snr,base_name)}
            values=np.full((3,3),np.nan)
            for x,a in enumerate(BETAS):
                for y,p in enumerate(BETAS):
                    row=audit.get((p,a))
                    if row and row["audited"]:
                        values[y,x]=row["lower_R_passes"]/row["planned"]
            cmap=plt.get_cmap("Greens").copy()
            cmap.set_bad("#e6eaee")
            ax.imshow(values,cmap=cmap,vmin=0,vmax=1)
            for y,p in enumerate(BETAS):
                for x,a in enumerate(BETAS):
                    r=audit.get((p,a))
                    label="No audit"
                    if r and r["audited"]:
                        label=f'{r["lower_R_passes"]}/{r["planned"]}'
                        if r["mean_certified_R"] is not None:label+=f'\nR {r["mean_certified_R"]:.3f}'
                    ax.text(x,y,label,ha="center",va="center",fontsize=9,color="white" if values[y,x]>.68 else "#182a42")
            ax.set_title(f"{snr:g} dB",weight="bold")
            ax.set_xticks(range(3),BETAS)
            ax.set_yticks(range(3),BETAS if not j else [])
            ax.set_xlabel("Audit Acc beta")
            if not j:ax.set_ylabel("Audit PSNR beta")
        fig.suptitle(f"Fixed V908-policy candidates | {scenario.replace('_',' ')} | {method.replace('_',' ')}",
                     fontsize=14,weight="bold",y=.958)
        text="Same candidates and measurements across cells · labels show small-R passes/planned and mean certified R"
        fig.text(.5,.045,text,ha="center",fontsize=8.6,color="#465c72")
        if fixture:fig.text(.5,.012,"ANALYTIC ENGINEERING FIXTURE",ha="center",fontsize=8)
        fig.subplots_adjust(top=.81,bottom=.16,wspace=.12)
        save(fig,figdir/f"v909_fixed_audit_grid_{scenario}_{method}")

        fig,axes=plt.subplots(1,len(snrs),figsize=(max(5,len(snrs)*4.25),4.7),squeeze=False,sharey=True)
        palette = plt.get_cmap("tab10")
        for j,snr in enumerate(snrs):
            ax=axes[0,j]
            for k,case in enumerate(cases):
                series = [a for a in paths[snr,scenario,method,case] if a]
                if not series:
                    continue
                usable = min(map(len,series))
                path = np.mean([values[:usable] for values in series],axis=0)
                ax.plot(np.arange(1,usable+1),path,lw=2 if case==base_name else 1.2,
                        ls="-" if case==base_name else "--",color=palette(k),alpha=.95)
            if not any(paths[snr,scenario,method,c] and any(paths[snr,scenario,method,c]) for c in cases):
                ax.text(.5,.5,"No control started",transform=ax.transAxes,ha="center",color="#52667e")
            ax.set_title(f"{snr:g} dB",weight="bold")
            ax.set_xlabel("Controller round")
            ax.set_ylim(.045,.52)
            ax.grid(axis="y",alpha=.18)
            if scenario in ("awgn_to_rayleigh","channel_roundtrip"):
                ax.axvline(settings["args"]["pre_rounds"]+.5,color="#647183",ls=":",lw=1)
                if scenario=="channel_roundtrip":
                    ax.axvline(settings["args"]["pre_rounds"]+settings["args"]["post_rounds"]+.5,
                               color="#647183",ls=":",lw=1)
        axes[0,0].set_ylabel("Actually transmitted R")
        handles=[plt.Line2D([],[],color=palette(k),ls="-" if case==base_name else "--",label=case)
                 for k,case in enumerate(cases)]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.045),ncol=3,frameon=False,fontsize=8.2)
        fig.suptitle(f"Acc 79% rate trajectories | {scenario.replace('_',' ')} | {method.replace('_',' ')}",
                     fontsize=14,weight="bold",y=.958)
        caption = ("ANALYTIC ENGINEERING FIXTURE · " if fixture else "")+"Mean of active repeats up to their shared horizon"
        fig.text(.5,.015,caption,ha="center",fontsize=8.3,color="#465c72")
        fig.subplots_adjust(top=.81,bottom=.27,wspace=.12)
        save(fig,figdir/f"v909_R_paths_{scenario}_{method}")


def save(fig,stem):
    import matplotlib.pyplot as plt
    for ext in ("png","svg"):
        fig.savefig(stem.with_suffix("."+ext),dpi=166,facecolor="white")
    plt.close(fig)
