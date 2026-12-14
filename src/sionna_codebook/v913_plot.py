"""Scientific figures for the common-QoS experiment and fixed independent audit."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from v76_io import read, write
from v80_common import csvout
from v910_plot import csv_rows
from v913_protocol import BASELINE, CONFIRMATION, SNRS, STATIONARY, THRESHOLDS, iter_traces, trace_metrics, truth


INK = "#17354a"
GRID = "#d9e4ea"
TARGET = "#af3f50"
METHOD = {"no_reset": ("No reset", "#08708b"), "reset": ("Reset", "#b45127")}
MODES = {"quality": "#105c82", "balanced": "#a74e25", "slim": "#5b638d"}
SCENARIOS = {"stationary_awgn": "Static AWGN", "stationary_rayleigh": "Static Rayleigh",
             "awgn_to_rayleigh": "AWGN → Rayleigh", "channel_roundtrip": "AWGN → Rayleigh → AWGN"}
METRICS = (("psnr", "psnr_db", "PSNR (dB)", 1, THRESHOLDS[0]),
           ("accuracy", "accuracy", "Accuracy (%)", 100, THRESHOLDS[1] * 100))


def figure_heading(fig, title, annotation):
    fig.suptitle(title, x=.078, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.text(.078, min(.915,.98-.40/fig.get_figheight()), annotation, fontsize=9, color="#4c687a")


def save(fig, folder, stem):
    for suffix in ("png", "svg"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=155, facecolor="#fbfcfd")
    plt.close(fig)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=.7, alpha=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#b1c2ca")
    ax.tick_params(labelsize=8, length=2, colors=INK)


def mean_and_range(ax, traces, accessor, color, limit, *, criterion=None):
    observations = defaultdict(list)
    breaches = []
    for _, rows, _ in traces:
        for r in rows:
            t, value = int(r["round"]), accessor(r)
            if value is None:
                continue
            observations[t].append(value)
            if criterion and truth(r[criterion]):
                breaches.append((t, value))
    if not observations:
        return
    x = range(1, min(max(observations), limit) + 1)
    def reduce(stat):
        return [stat(observations[t]) if observations[t] else np.nan for t in x]
    ax.fill_between(x, reduce(min), reduce(max), color=color, alpha=.13, lw=0)
    ax.plot(x, reduce(mean), color=color, lw=1.6)
    if breaches:
        ax.scatter(*zip(*breaches), color=color, marker="x", s=12, linewidths=.8, zorder=5)


def channel_bands(ax, schedule, *, labels=False):
    clock = 0
    for length, context in schedule:
        if context.startswith("rayleigh"):
            ax.axvspan(clock + .5, clock + length + .5, color="#e9f2f4", zorder=0)
        if clock:
            ax.axvline(clock + .5, color="#526a7b", ls=":", lw=1)
        if labels:
            text = "Slow Rayleigh" if context.startswith("rayleigh") else "AWGN"
            ax.text(clock + length / 2 + .5, .95, text, ha="center", va="top",
                    transform=ax.get_xaxis_transform(), fontsize=8, color=INK)
        clock += length
    ax.set_xlim(.5, clock + .5)
    return clock


def collect_confirmation(root):
    table, traces = [], defaultdict(list)
    for path, summary, rounds in iter_traces(root / "confirmation"):
        if summary["stage"] != "confirmation":
            raise ValueError("Confirmation plot requires locked-beta confirmation traces")
        r = trace_metrics(summary, rounds)
        gate = summary["recommendation"]
        observed = gate.get("certificate")
        if observed and (observed["n"] != 1250 or observed["beta"] != 3.2 or gate["audit_queries"] != 1):
            raise ValueError(f"Unexpected independent audit evidence: {path}")
        r.update(frozen_R=summary.get("proposal", {}).get("r"), recommended_R=gate.get("r"),
                 outcome=gate["status"], audit_n=observed["n"] if observed else None,
                 audit_psnr_lower=observed["lower"][0] if observed else None,
                 audit_acc_lower=observed["lower"][1] if observed else None)
        cuts = np.cumsum([n for n, _ in summary["schedule"]])
        if len(cuts) > 1:
            for i, edge in enumerate(cuts[:-1]):
                changed = rounds[edge:cuts[i + 1]]
                r[f"shift_{i+1}_first_clear_window_delay"] = next(
                    (j for j in range(len(changed) - 4)
                     if all(not truth(v["raw_violation"]) for v in changed[j:j + 5])), None)
                r[f"shift_{i+1}_breaches"] = sum(truth(v["raw_violation"]) for v in changed)
                r[f"shift_{i+1}_observed_rounds"] = len(changed)
        table.append(r)
        traces[(r["snr"], r["scenario"], r["beta_case"])].append((summary, rounds, path))
    return table, traces


def measured_optima(reference):
    by_context = defaultdict(list)
    for r in reference:
        by_context[r["context"]].append(r)
    optima = {}
    for ctx, rows in sorted(by_context.items()):
        eligible = [r for r in rows if (float(r["psnr"]) >= THRESHOLDS[0]
                    and float(r["accuracy"]) >= THRESHOLDS[1] and float(r["latency"]) <= THRESHOLDS[2])]
        optima[ctx] = min(eligible, key=lambda r:(float(r["r"]), float(r["latency"]), r["action"])) if eligible else None
    return optima


def transceiver_figure(folder, reference, source, *, stem="fig01_transceiver_rate_qos"):
    fig, axes = plt.subplots(3, 3, figsize=(12.9, 8.7), sharex=True, sharey="row")
    fields = (*METRICS, ("latency", None, "Compute latency (ms)", 1, THRESHOLDS[2]))
    for col, snr in enumerate(SNRS):
        for row, (field, _, label, mult, target) in enumerate(fields):
            ax = axes[row, col]
            ax.axhline(target, color=TARGET, ls=":", lw=1.05)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"{snr:g} dB", fontweight="bold")
            if row == 2:
                ax.set_xlabel("R = c / 96")
                ax.set_yscale("log")
            for channel, line in (("awgn", "-"), ("rayleigh", "--")):
                for mode, color in MODES.items():
                    points = sorted((r for r in reference if r["context"] == f"{channel}{snr:g}" and r["mode"] == mode),
                                    key=lambda r:float(r["r"]))
                    x = [float(r["r"]) for r in points]
                    y = [float(r[field]) * mult for r in points]
                    if row != 2:
                        ax.fill_between(x, [float(r[field+"_mc_low"])*mult for r in points],
                                        [float(r[field+"_mc_high"])*mult for r in points], color=color, lw=0, alpha=.09)
                    ax.plot(x, y, line, color=color, marker=".", ms=2.2, lw=1.25)
            style(ax)
    handles = [Line2D([0], [0], color=color, label=mode) for mode, color in MODES.items()]
    handles.extend(Line2D([0],[0], color=INK, ls=ls, label=name) for name, ls in (("AWGN","-"),("Slow Rayleigh","--")))
    handles.append(Line2D([0],[0], color=TARGET, ls=":", label="Common QoS"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.022), ncol=6, frameon=False, fontsize=8.5)
    first = reference[0]
    figure_heading(fig, "Frozen slimmable transceiver across rate, SNR and channel",
                   f"{source}   ·   {first['unique_images']} fixed images and {first['fresh_channel_draws']} channel draws per R   ·   Measured grid")
    fig.subplots_adjust(left=.078,right=.98,top=.86,bottom=.13,hspace=.22,wspace=.17)
    save(fig, folder, stem)


def stationary_figure(folder, traces, selected, optima, source):
    fig, axes = plt.subplots(4, 3, figsize=(12.9, 9.4), sharey="row")
    for channel_index, scene in enumerate(STATIONARY):
        for col,snr in enumerate(SNRS):
            options = traces[snr, scene, selected]
            schedule = options[0][0]["schedule"]
            channel = schedule[0][1]
            for k, (field, label) in enumerate((("query_r","Transmitted R"),("safe_count","Eligible actions"))):
                ax = axes[2*channel_index+k,col]
                end = channel_bands(ax, schedule)
                mean_and_range(ax, options, lambda r:float(r[field]), METHOD["no_reset"][1], end)
                if k == 0:
                    ax.set_ylim(.04,.54)
                    target = optima[channel]
                    if target:
                        ax.axhline(float(target["r"]), color="#4d6474", ls="--", lw=1.15)
                    ax.set_title(f"{SCENARIOS[scene]}  ·  {snr:g} dB", fontsize=10,fontweight="bold")
                if not any(rr for _,rr,_ in options):
                    ax.text(.5,.5,"No safe start",transform=ax.transAxes,ha="center",color=INK)
                if col == 0:
                    ax.set_ylabel(label)
                if channel_index == 1 and k == 1:
                    ax.set_xlabel("Controller round")
                style(ax)
    figure_heading(fig, "Stationary SafeBO rate search and safe-set growth",
                   f"{source}   ·   {selected}   ·   Shading = repeat min–max   ·   Dashed R = best feasible measured-grid mean")
    fig.subplots_adjust(left=.078,right=.98,top=.87,bottom=.065,hspace=.39,wspace=.17)
    save(fig,folder,"fig02_stationary_rate_search")


def posterior_figure(folder, option, reference, source, context):
    summary, rounds, path = option
    snapshots = read(path.with_name("posterior_snapshots.json"))
    name = f"fig03_GP_process_{context}"
    if not snapshots:
        fig, ax = plt.subplots(figsize=(9,3))
        ax.set_axis_off()
        ax.text(.5,.50,f"{context} · no posterior snapshots\nStatus: {summary['status']}",
                ha="center",va="center",transform=ax.transAxes,color=INK)
        figure_heading(fig,"SafeBO posterior snapshots",source)
        save(fig,folder,name)
        return name
    mode = Counter(r["action"].split("_")[1] for r in rounds).most_common(1)[0][0]
    snapshots = {int(s["round"]):s for s in snapshots}
    chosen = sorted(set(snapshots).intersection((1,10,20,40)) | {max(snapshots)})
    ref = sorted((r for r in reference if r["context"]==context and r["mode"]==mode),key=lambda r:float(r["r"]))
    fig, axes = plt.subplots(2,len(chosen),figsize=(max(8,3.15*len(chosen)),6.35),squeeze=False,sharey="row",sharex=True)
    safe_color, exp_color, opt_color = "#207a71", "#7857a2", "#e08d2b"
    for col,t in enumerate(chosen):
        state = snapshots[t]
        indices = [i for i,k in enumerate(state["keys"]) if k.endswith("_"+mode)]
        rate = np.array([int(state["keys"][i].split("_")[0][1:])/96 for i in indices])
        slate = [(r["query_r"],r) for r in rounds[:t] if r["action"].endswith("_"+mode)]
        for row,(field,column,label,mult,target) in enumerate(METRICS):
            ax = axes[row,col]
            ax.axhline(target,color=TARGET,ls="--",lw=1.05)
            lo = [state["lower"][i][row]*mult for i in indices]
            hi = [state["upper"][i][row]*mult for i in indices]
            mid = [state["mean"][i][row]*mult for i in indices]
            ax.fill_between(rate,lo,hi,color="#2384ba",alpha=.13,lw=0)
            ax.plot(rate,mid,color="#11688f",lw=1.25)
            ax.plot([float(r["r"]) for r in ref],[float(r[field])*mult for r in ref],
                    color="#798089",lw=1.15,marker=".",ms=2.5)
            ax.scatter([float(p) for p,_ in slate],[float(r[column])*mult for _,r in slate],
                       marker="x",color="#2f7849",lw=.75,s=13,zorder=5)
            for ix,x in zip(indices,rate):
                if state["safe"][ix]:
                    color = opt_color if state["minimizers"][ix] else exp_color if state["expanders"][ix] else safe_color
                    ax.bar(x,.045,bottom=.02,width=.95/96,color=color,lw=0,transform=ax.get_xaxis_transform())
            if row == 0:
                ax.set_title(f"After round {t}",fontsize=10)
            if row == 1:
                ax.set_xlabel("R = c / 96")
                ax.set_ylim(69,100)
            else:
                ax.set_ylim(25,46)
            if col == 0:
                ax.set_ylabel(label)
            ax.set_xlim(.05,.515)
            style(ax)
    handles = [Line2D([0],[0],color="#11688f",label="GP mean and band"),
               Line2D([0],[0],color="#798089",marker=".",label="Measured reference"),
               Line2D([0],[0],color="#2f7849",marker="x",ls="",label="Queries"),
               Line2D([0],[0],color=TARGET,ls="--",label="Common QoS"),
               Patch(color=opt_color,label=r"$M_t$"),Patch(color=exp_color,label=r"$G_t\setminus M_t$"),
               Patch(color=safe_color,label=r"Remaining $S_t$")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.043),ncol=4,frameon=False,fontsize=8.3)
    figure_heading(fig,f"Sequential SafeBO posterior  |  {context}  |  {mode}",
                   f"{source}   ·   {summary['beta_case']}   ·   Replicate {summary['replicate']+1}   ·   Axes focus on QoS; band can extend off-axis")
    fig.subplots_adjust(left=.075,right=.985,top=.86,bottom=.22,hspace=.22,wspace=.12)
    save(fig,folder,name)
    return name


def shift_figure(folder, traces, selected, optima, scenario, source, stem):
    fig, axes = plt.subplots(3,3,figsize=(13.0,8.3),sharey="row")
    metrics = (("query_r","Transmitted R",1,None,None),
               ("psnr_db","PSNR (dB)",1,THRESHOLDS[0],"psnr_violation"),
               ("accuracy","Accuracy (%)",100,THRESHOLDS[1]*100,"accuracy_violation"))
    for col,snr in enumerate(SNRS):
        all_options = traces[snr,scenario,selected]
        schedule = all_options[0][0]["schedule"]
        for i,(field,label,scale,target,criterion) in enumerate(metrics):
            ax=axes[i,col]
            end=channel_bands(ax,schedule,labels=i==0)
            if i==0:
                ax.set_title(f"{snr:g} dB",fontweight="bold")
                ax.set_ylim(.045,.56)
                clock=0
                for length,channel in schedule:
                    best=optima[channel]
                    if best:
                        ax.hlines(float(best["r"]),clock+.5,clock+length+.5,color="#536b7a",ls="--",lw=1.1)
                    clock+=length
            if target is not None:
                ax.axhline(target,color=TARGET,ls="--",lw=1.05)
            for method,(_,color) in METHOD.items():
                options=[a for a in all_options if a[0]["method"]==method]
                mean_and_range(ax,options,lambda r:float(r[field])*scale,color,end,criterion=criterion)
            if not any(rr for _,rr,_ in all_options):
                ax.text(.51,.49,"No safe start",transform=ax.transAxes,ha="center",color=INK)
            if col==0:
                ax.set_ylabel(label)
            if i==2:
                ax.set_xlabel("Controller round")
            style(ax)
    handles=[Line2D([0],[0],color=color,label=name) for name,color in METHOD.values()]
    handles += [Line2D([0],[0],color=TARGET,ls="--",label="Common QoS"),
                Line2D([0],[0],color="#536b7a",ls="--",label="Measured-grid R reference"),
                Line2D([0],[0],color=INK,marker="x",ls="",label="Individual breach")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.023),ncol=5,frameon=False,fontsize=8.6)
    figure_heading(fig,f"Known channel shift  |  {SCENARIOS[scenario]}",
                   f"{source}   ·   {selected}   ·   Nominal SNR fixed in each column   ·   Same QoS in every panel")
    fig.subplots_adjust(left=.078,right=.983,top=.865,bottom=.11,hspace=.24,wspace=.16)
    save(fig,folder,stem)


def margins_figure(folder, traces, selected, source):
    fig, axes = plt.subplots(2,3,figsize=(12.9,6.5),sharey="row")
    for col,snr in enumerate(SNRS):
        all_options=traces[snr,"awgn_to_rayleigh",selected]
        schedule=all_options[0][0]["schedule"]
        for i,(metric,_,label,scale,target) in enumerate(METRICS):
            ax=axes[i,col]
            end=channel_bands(ax,schedule)
            ax.axhline(0,color=TARGET,ls="--",lw=1)
            if i==0:
                ax.set_title(f"{snr:g} dB",fontweight="bold")
            if col==0:
                ax.set_ylabel("PSNR margin (dB)" if i==0 else "Accuracy margin (pp)")
            if i==1:
                ax.set_xlabel("Controller round")
            for method,(_,color) in METHOD.items():
                empirical, gp = defaultdict(list), defaultdict(list)
                field=f"query_gp_{metric}_lower"
                for s,rows,_ in all_options:
                    if s["method"]!=method:
                        continue
                    for r in rows:
                        t=int(r["round"])
                        gp[t].append(float(r[field])*scale-target)
                        if truth(r["selected_current_empirical_certificate"]):
                            cert=json.loads(r["selected_current_certificate"])
                            empirical[t].append(float(cert["lower"][i])*scale-target)
                xx=range(1,end+1)
                for group,pattern,opacity in ((gp,":",.85),(empirical,"-",1.)):
                    ax.plot(xx,[mean(group[t]) if group[t] else np.nan for t in xx],
                            ls=pattern,color=color,alpha=opacity,lw=1.3)
            if not any(rows for _,rows,_ in all_options):
                ax.text(.51,.49,"No safe start",transform=ax.transAxes,ha="center",color=INK)
            ax.set_yscale("symlog",linthresh=1.)
            style(ax)
    handles=[Line2D([0],[0],color=color,label=name) for name,color in METHOD.values()]
    handles += [Line2D([0],[0],color=INK,ls=":",label="GP lower bound"),
                Line2D([0],[0],color=INK,ls="-",label="Available online confirmation lower bound"),
                Line2D([0],[0],color=TARGET,ls="--",label="Constraint boundary")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.025),ncol=5,frameon=False,fontsize=8)
    figure_heading(fig,"PSNR and Accuracy margins at actually transmitted actions",
                   f"{source}   ·   {selected}   ·   Lower bound minus common target   ·   Missing confirmation bounds are left blank")
    fig.subplots_adjust(left=.085,right=.983,top=.84,bottom=.15,hspace=.28,wspace=.16)
    save(fig,folder,"fig05_qos_bound_margins")


def beta_selection_figure(folder, scores, records, selected, source):
    fig, ax=plt.subplots(figsize=(10,5.5))
    names=[r["beta_case"] for r in scores]
    groups=defaultdict(list)
    for r in records:
        groups[r["beta_case"],float(r["snr"])].append(r)
    rates=np.full((len(names),len(SNRS)),np.nan)
    descriptions={}
    for i,case in enumerate(names):
        for j,snr in enumerate(SNRS):
            rows=groups[case,snr]
            completed=[float(r["tail_R"]) for r in rows if truth(r["completed"])]
            if completed:
                rates[i,j]=mean(completed)
            descriptions[i,j]=(f"{rates[i,j]:.3f}" if completed else "No terminal R") + (
                f"\n{len(completed)}/{len(rows)} complete · {sum(int(r['raw_violations']) for r in rows)} breaches")
    ax.imshow(rates,cmap="Blues_r",aspect="auto",vmin=.08,vmax=.5,alpha=.68)
    ax.set_xticks(range(len(SNRS)),[f"{s:g} dB" for s in SNRS],fontsize=10)
    ax.set_yticks(range(len(names)),[r["beta_case"]+(" • locked" if r["beta_case"]==selected else "")+
        (" • excluded" if not truth(r["eligible"]) else "") for r in scores],fontsize=10)
    for (i,j),label in descriptions.items():
        ax.text(j,i,label,va="center",ha="center",fontsize=9,color=INK,fontweight="bold" if names[i]==selected else "normal")
    ax.set_xticks(np.arange(-.5,len(SNRS),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(names),1),minor=True)
    ax.grid(which="minor",color="#fbfcfd",lw=2)
    ax.tick_params(which="both",length=0,pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    figure_heading(fig,"Development-only selection of one beta pair",
                   f"{source}   ·   Mean tail R among completed traces   ·   Paired controller runs   ·   Final audit unread")
    fig.subplots_adjust(left=.175,right=.978,top=.82,bottom=.11)
    save(fig,folder,"fig06_development_beta_grid")


def audit_figure(folder, table, selected, source):
    categories=[(scenario,method) for scenario in CONFIRMATION for method in METHOD
                if method=="no_reset" or scenario not in STATIONARY]
    labels=["AWGN","Rayleigh","Shift\nNo reset","Shift\nReset","Return\nNo reset","Return\nReset"]
    cases=tuple(dict.fromkeys((BASELINE,selected)))
    fig,axes=plt.subplots(2,3,figsize=(13.4,7.),sharey="row")
    palette=("#337486","#b45236")
    counts=[]
    width=.34 if len(cases)==2 else .5
    for col,snr in enumerate(SNRS):
        axes[0,col].set_title(f"{snr:g} dB",fontweight="bold")
        for k,case in enumerate(cases):
            offset=(k-(len(cases)-1)/2)*width
            for i,(scenario,method) in enumerate(categories):
                rs=[r for r in table if (r["snr"],r["scenario"],r["method"],r["beta_case"])==(snr,scenario,method,case)]
                rates=[r["tail_R"] for r in rs if r["tail_R"] is not None]
                accepted=[r["recommended_R"] for r in rs if r["outcome"]=="certified_lower_r"]
                guard_only=sum(r["outcome"]=="certified_guard_only" for r in rs)
                x=i+offset
                n=len(rs)
                counts.append(dict(snr=snr,scenario=scenario,method=method,beta_case=case,planned=n,
                    started=sum(r["started"] for r in rs),low_r_pass=len(accepted),r_max_pass=guard_only,
                    no_candidate=sum(r["frozen_R"] is None for r in rs),
                    audit_failed=sum(r["outcome"]=="abstain_audit_failed" for r in rs),
                    mean_operating_R=mean(rates) if rates else None,
                    mean_approved_lower_R=mean(accepted) if accepted else None))
                axes[0,col].bar(x,len(accepted)/n,width*.89,color=palette[k],lw=0)
                axes[0,col].bar(x,guard_only/n,width*.89,bottom=len(accepted)/n,color="none",edgecolor=palette[k],
                               hatch="////",lw=.6)
                axes[0,col].text(x,(len(accepted)+guard_only)/n+.028,f"{len(accepted)}/{n}",
                                ha="center",color=palette[k],fontsize=7.3)
                if rates:
                    axes[1,col].scatter(x,mean(rates),color=palette[k],marker="o",s=24,zorder=4)
                if accepted:
                    axes[1,col].scatter(x,mean(accepted),edgecolor=palette[k],facecolor="white",
                                       marker="D",s=31,zorder=5,lw=1.05)
        axes[0,col].set_ylim(0,1.12)
        axes[1,col].set_ylim(.04,.53)
        axes[0,col].set_xticks(range(len(labels)),[""]*len(labels))
        axes[1,col].set_xticks(range(len(labels)),labels,fontsize=7.2)
        for ax in axes[:,col]:
            style(ax)
    axes[0,0].set_ylabel("Fraction of planned runs")
    axes[1,0].set_ylabel("R = c / 96")
    handles=[Patch(color=palette[k],label=case) for k,case in enumerate(cases)]
    handles += [Patch(edgecolor=INK,facecolor="none",hatch="////",label="Pass at R=0.5"),
                Line2D([0],[0],color=INK,marker="o",ls="",label="Mean tail R"),
                Line2D([0],[0],color=INK,marker="D",markerfacecolor="white",ls="",label="Mean approved low R")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.025),ncol=5,frameon=False,fontsize=8)
    select_note="Baseline selected, measured once" if len(cases)==1 else "Baseline and locked beta pair"
    figure_heading(fig,"Independent audit at fixed PSNR and Accuracy targets",
                   f"{source}   ·   {select_note}   ·   Each candidate locked before the audit   ·   1,250 images, β=3.2")
    fig.subplots_adjust(left=.075,right=.98,top=.85,bottom=.16,hspace=.14,wspace=.16)
    save(fig,folder,"fig07_independent_audit")
    return counts


def guard_figure(folder, guards, source):
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.6))
    for i,(m,_,label,scale,target) in enumerate(METRICS):
        ax=axes[i]
        bound_key = "psnr_lower" if m == "psnr" else "acc_lower"
        ax.axhline(target,color=TARGET,ls="--",lw=1)
        for panel,color in (("original_750","#708497"),("expanded_2750","#0f7792")):
            for ch,style_line in (("awgn","-"),("rayleigh","--")):
                y=[next(float(r[bound_key])*scale for r in guards if r["required_seed"]=="True" and
                   r["context"]==f"{ch}{snr:g}" and r["panel"]==panel) for snr in SNRS]
                ax.plot(SNRS,y,style_line,marker="o",ms=4,color=color,lw=1.45)
        ax.set_ylabel(label+" lower bound")
        ax.set_xlabel("Nominal SNR (dB)")
        ax.set_xticks(SNRS)
        style(ax)
    handles=[Line2D([0],[0],color=c,label=l) for c,l in (("#708497","750 images"),("#0f7792","2,750 images"))]
    handles += [Line2D([0],[0],color=INK,ls=ls,label=ch) for ls,ch in (("-","AWGN"),("--","Slow Rayleigh"))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.015),ncol=4,frameon=False,fontsize=8.2)
    figure_heading(fig,"Required seed qualification at R = 0.5",
                   f"{source}   ·   Same quality decoder and β=3.2   ·   Seed must pass both channels for a shift")
    fig.subplots_adjust(left=.103,right=.978,top=.80,bottom=.20,wspace=.32)
    save(fig,folder,"fig08_guard_precision")


def render(root):
    root=Path(root)
    folder=root/"figures"
    folder.mkdir(exist_ok=True)
    settings=read(root/"settings.json")
    selection=read(root/"v913_locked_beta.json")
    selected=selection["selected"]
    reference=csv_rows(root/"confirmation"/"measured_reference_summary.csv")
    ref_status=read(root/"confirmation"/"reference_status.json")
    measured = settings["execution"]=="actual_neural_per_query"
    hardware = read(root/"model_provenance.json")["hardware"]
    source = f"{hardware.get('name', 'GPU')} neural measurements" if measured else "ANALYTIC ENGINEERING FIXTURE"
    reference_source = source
    if ref_status.get("reused_reference"):
        reference_source = "Verified previous neural reference" if measured else "Verified previous analytic reference"
    table,traces=collect_confirmation(root)
    optima=measured_optima(reference)
    csvout(table,root/"v913_confirmation_trials.csv")
    csvout([dict(context=ctx,best_mean_R=float(r["r"]) if r else None,action=r["action"] if r else None,
                 scope="post-hoc measured mean grid") for ctx,r in optima.items()],root/"v913_reference_R_grid.csv")
    transceiver_figure(folder,reference,reference_source)
    stationary_figure(folder,traces,selected,optima,source)
    names=[]
    for snr in SNRS:
        for scene in STATIONARY:
            option=min(traces[snr,scene,selected],key=lambda a:a[0]["replicate"])
            names.append(posterior_figure(folder,option,reference,source,option[0]["schedule"][0][1]))
    shift_figure(folder,traces,selected,optima,"awgn_to_rayleigh",source,"fig04a_shift_reset")
    shift_figure(folder,traces,selected,optima,"channel_roundtrip",source,"fig04b_roundtrip_reset")
    margins_figure(folder,traces,selected,source)
    beta_selection_figure(folder,csv_rows(root/"v913_beta_selection.csv"),
                          csv_rows(root/"v913_development_trials.csv"),selected,source)
    counts=audit_figure(folder,table,selected,source)
    csvout(counts,root/"v913_independent_audit_comparison.csv")
    guard_figure(folder,csv_rows(root/"v913_guard_comparison.csv"),source)
    write(dict(thresholds=THRESHOLDS,beta_case=selected,figure_formats=["png","svg"],
        measured_reference="fig01_transceiver_rate_qos",stationary="fig02_stationary_rate_search",posterior=names,
        shift=["fig04a_shift_reset","fig04b_roundtrip_reset"],bounds="fig05_qos_bound_margins",
        beta_selection="fig06_development_beta_grid",audit="fig07_independent_audit",guard="fig08_guard_precision"),
        root/"FIGURE_GUIDE.json")
