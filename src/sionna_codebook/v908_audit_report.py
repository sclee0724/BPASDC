"""Score one recorded independent audit at three Acc confidence margins."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import zipfile

from v76_io import read, write, fingerprint
from v80_common import csvout


BETAS = (3.2, 2.8, 2.4)
THRESHOLDS = (31., .79, 100.)
ENDPOINTS = ("v907", "v906_local24")


def rescore(certificate, beta, thresholds=THRESHOLDS, *, psnr_beta=3.2):
    """Recover the original metric SEs from the full-precision 3.2 bounds."""
    if beta not in BETAS or psnr_beta not in BETAS:
        raise ValueError("Unexpected PSNR or Acc audit beta")
    if (certificate["beta"] != 3.2 or certificate.get("accuracy_beta",3.2) != 3.2
            or certificate.get("psnr_beta",3.2) != 3.2 or certificate["n"] != 1250):
        raise ValueError("Expected an original, 1250-image V907 audit at beta 3.2")
    psnr, acc = map(float,certificate["mean"][:2])
    original_psnr_lower, original_acc_lower = map(float,certificate["lower"])
    delay_upper = float(certificate["latency_upper"])
    if (not all(map(math.isfinite,(acc,psnr,original_psnr_lower,original_acc_lower,delay_upper)))
            or not 0 <= acc <= 1 or original_acc_lower >= acc or original_psnr_lower > psnr):
        raise ValueError("Invalid original audit statistics")
    sem = (acc - original_acc_lower) / 3.2
    psnr_sem = (psnr - original_psnr_lower) / 3.2
    # This form preserves the original baseline value exactly for beta == 3.2.
    lower = original_acc_lower + (3.2-beta)*sem
    psnr_lower = original_psnr_lower + (3.2-psnr_beta)*psnr_sem
    psnr_ok = psnr_lower >= thresholds[0]
    delay_ok = delay_upper <= thresholds[2]
    acc_ok = lower >= thresholds[1]
    if bool(certificate["passed"]) != (original_psnr_lower >= thresholds[0] and delay_ok and original_acc_lower >= thresholds[1]):
        raise ValueError("Recorded audit outcome disagrees with the original bounds")
    return dict(audit_acc_mean=acc, audit_acc_sem=sem, audit_acc_lower=lower,
                audit_psnr_mean=psnr,audit_psnr_sem=psnr_sem,audit_psnr_lower=psnr_lower,
                audit_latency_upper_ms=delay_upper,
                acc_pass=acc_ok, psnr_pass=psnr_ok, latency_pass=delay_ok,
                audit_pass=acc_ok and psnr_ok and delay_ok)


def locked_endpoint(summary, endpoint):
    pair = summary.get("paired_endpoint")
    if summary["status"] == "completed" and not pair:
        raise ValueError("Completed controls must include the V907 paired endpoint")
    if pair and (not pair["both_candidates_locked_before_audit"] or not pair["no_retry_after_audit"]):
        raise ValueError("Unexpected audit access before both candidates were locked")
    if endpoint == "v907" and pair:
        return pair["proposal"],pair["recommendation"],pair["selection_reason"]
    return summary["proposal"],summary["recommendation"],"original_local24" if pair else summary["status"]


def score_trace(summary, *, psnr_beta=3.2, thresholds=THRESHOLDS):
    if tuple(summary["thresholds"]) != tuple(thresholds):
        raise ValueError("The recorded audit thresholds do not match the experiment plan")
    shared = {key:summary[key] for key in ("trace_id","snr","scenario","method","replicate","status","rounds")}
    shared.update(profile=summary.get("profile", "P31_A79"), control_violations=summary["violations"])
    rows = []
    for endpoint in ENDPOINTS:
        proposal, recorded, selection = locked_endpoint(summary,endpoint)
        action, rate = proposal.get("action"),proposal.get("r")
        cert = recorded.get("certificate")
        if ((action is None) != (rate is None) or (bool(cert) != bool(recorded.get("audit_accessed")))
                or (bool(cert) != (action is not None))):
            raise ValueError("Expected exactly one recorded audit per frozen candidate")
        if cert and (recorded.get("audit_queries") != 1 or recorded.get("alternative_candidate_after_audit")):
            raise ValueError("Unexpected independent audit retry")
        if cert and cert["passed"] and (recorded["action"],recorded["r"]) != (action,rate):
            raise ValueError("Audit does not match the frozen candidate")
        for beta in BETAS:
            stat = rescore(cert,beta,thresholds,psnr_beta=psnr_beta) if cert else {}
            passed = bool(stat.get("audit_pass"))
            result = "not_audited"
            if cert:
                result = ("certified_lower_r" if rate < .5-1e-12 else "certified_guard_only") if passed else "abstain_audit_failed"
            if cert and beta == psnr_beta == 3.2 and result != recorded["status"]:
                raise ValueError("V908 baseline differs from the recorded V907 audit")
            rows.append(dict(shared,endpoint=endpoint,frozen_action=action,frozen_R=rate,
                fixed_candidate_reason=selection,
                audit_evidence_id=f'{summary["trace_id"]}/{action}' if cert else None,
                audit_image_count=cert["n"] if cert else 0, acc_beta=beta,psnr_beta=psnr_beta,latency_beta=3.2,
                audited=bool(cert),outcome=result,recommended_R=rate if passed else None,
                lower_R_pass=result=="certified_lower_r",**stat))
    return rows


def score_run(settings, plan, summaries, output, make_figure, source_label):
    expected = {fingerprint(job)[:16] for job in plan}
    actual = [s["trace_id"] for s in summaries]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Finish all planned V907/V908 control traces before generating the beta report")
    args = settings["args"]
    if (args["acc_gp_beta"],args["acc_confirm_beta"],args["audit_draws"]) != (2.8,2.8,3):
        raise ValueError("Expected the both28 controller and original three audit draws")
    rows = [row for s in summaries for row in score_trace(s)]
    rows.sort(key=lambda r:(r["snr"],r["scenario"],r["method"],r["endpoint"],r["replicate"],-r["acc_beta"]))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["snr"],row["scenario"],row["method"],row["endpoint"],row["acc_beta"]].append(row)
    rollup = []
    for (snr,scenario,method,endpoint,beta), trials in sorted(grouped.items()):
        audited = [r for r in trials if r["audited"]]
        passed = [r for r in audited if r["audit_pass"]]
        rollup.append(dict(snr=snr,scenario=scenario,method=method,endpoint=endpoint,acc_beta=beta,
                           planned=len(trials),control_completed=sum(r["status"]=="completed" for r in trials),
                           guard_infeasible=sum(r["status"]=="guard_infeasible" for r in trials),
                           audited=len(audited),passes=len(passed),
                           lower_R_passes=sum(r["lower_R_pass"] for r in passed),
                           pass_fraction_among_audited=len(passed)/len(audited) if audited else None,
                           pass_fraction_among_planned=len(passed)/len(trials),
                           mean_frozen_R=mean(r["frozen_R"] for r in audited) if audited else None,
                           mean_recommended_R_if_passed=mean(r["recommended_R"] for r in passed) if passed else None))
    output.mkdir(parents=True,exist_ok=True)
    csvout(rows,output/"audit_beta_paired_trials.csv")
    csvout(rollup,output/"audit_beta_comparison.csv")
    write(dict(source=source_label, execution=settings["execution"], primary_endpoint="v907",
               fixed_acc_target=.79, acc_betas=list(BETAS), psnr_latency_beta=3.2,
               physical_images_per_audit=1250, channel_draws=3, extra_audit_requests_for_beta_comparison=0,
               observed_original_audit_requests=sum(s.get("paired_endpoint",{}).get("physical_audit_calls",0)
                                                   for s in summaries),
               selection_uses_audit=False,
               scope="Each fixed action is audited under the original V907 protocol. Alternatives share its observed mean and SE. Beta changes reported eligibility, not the action or R.",
               recommendation_scope="Rows at different betas are matched views of one audit. Conditional means omit failures.",
               uncertainty="Changing accuracy beta changes the strength of the final lower bound, not measured transceiver accuracy."),
          output/"audit_beta_protocol.json")
    if make_figure:
        render(output,grouped,settings,source_label)
    return rollup


def summarize_audit_beta(output, make_figure=True):
    output = Path(output)
    return score_run(read(output/"settings.json"),read(output/"plan.json"),
                     [read(path) for path in sorted((output/"traces").glob("*/summary.json"))],
                     output,make_figure,"This run, recorded fixed-candidate audit")


def summarize_archive(archive, output, make_figure=True):
    with zipfile.ZipFile(archive) as z:
        status = json.loads(z.read("run_status.json"))
        if status["status"] != "completed" or status["accounting"]["errors"]:
            raise ValueError("Expected a completed archive with no accounting errors")
        return score_run(json.loads(z.read("settings.json")),json.loads(z.read("plan.json")),
            [json.loads(z.read(p)) for p in sorted(z.namelist()) if p.startswith("traces/") and p.endswith("/summary.json")],
            Path(output),make_figure,"Recorded V907/V908 archive reanalysis")


def render(output, grouped, settings, source_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    folder = output/"figures"
    folder.mkdir(exist_ok=True)
    for snr,scenario,method,endpoint,beta in sorted(grouped):
        if endpoint != "v907" or beta != 3.2:
            continue
        fig,(rate,rec) = plt.subplots(1,2,figsize=(10.8,4.85),gridspec_kw={"width_ratios":[1,1.24]})
        fig.subplots_adjust(left=.092,right=.964,top=.76,bottom=.24,wspace=.30)
        fig.text(.09,.955,"Fixed-candidate Acc 79% audit",fontsize=17,weight="bold",va="top")
        fig.text(.09,.862,f"{snr:g} dB · {scenario.replace('_',' ')} · {method.replace('_',' ')} · "
                         "V907 candidates · PSNR / latency beta = 3.2",fontsize=10,color="#4b6176")
        for i,b in enumerate(BETAS):
            trials = grouped[snr,scenario,method,endpoint,b]
            checked = sorted((r for r in trials if r["audited"]),key=lambda r:r["replicate"])
            good = [r for r in checked if r["audit_pass"]]
            if checked:
                frac = len(good)/len(checked)
                rate.bar(i,frac,width=.52,color="#3b7c88",zorder=3)
                rate.text(i,frac+.042,f"{len(good)}/{len(checked)}",ha="center",va="bottom",fontsize=10)
            else:
                rate.text(i,.09,"No audit",ha="center",fontsize=9,color="#687a8c")
            for j,r in enumerate(checked):
                shift = (j-(len(checked)-1)/2)*min(.11,.46/len(checked))
                if r["audit_pass"]:
                    rec.scatter(i+shift,r["recommended_R"],s=55,color="#127963",marker="D",zorder=4)
                else:
                    rec.scatter(i+shift,r["frozen_R"],s=51,color="#a2535f",marker="x",zorder=4)
        rate.set_ylim(0,1.15)
        rate.set_yticks([0,.25,.5,.75,1])
        rate.yaxis.set_major_formatter(PercentFormatter(1))
        rate.set_ylabel("Pass rate among audited runs")
        rate.set_title("Independent audit pass rate",loc="left",fontsize=12,weight="bold")
        rec.set_ylabel("R")
        rec.set_title("Recommended R and failed candidates",loc="left",fontsize=12,weight="bold")
        base = grouped[snr,scenario,method,endpoint,3.2]
        candidate_rates = [r["frozen_R"] for r in base if r["audited"]]
        if candidate_rates:
            pad = max(.015,(max(candidate_rates)-min(candidate_rates))*.22)
            rec.set_ylim(max(0,min(candidate_rates)-pad),min(.55,max(candidate_rates)+pad))
        else:
            rec.text(.5,.5,"No candidate audited",transform=rec.transAxes,ha="center",color="#687a8c")
        for ax in (rate,rec):
            ax.set_xticks(range(len(BETAS)),[f"{b:.1f}" for b in BETAS])
            ax.set_xlim(-.51,len(BETAS)-.49)
            ax.set_xlabel("Acc beta")
            ax.set_axisbelow(True)
            ax.grid(axis="y",alpha=.20)
            ax.spines[["top","right"]].set_visible(False)
        fig.legend(handles=[Line2D([],[],ls="",marker="D",color="#127963",label="Audit pass and recommended R"),
                            Line2D([],[],ls="",marker="x",color="#a2535f",label="Audit fail, shown at its fixed candidate R")],
                   loc="lower center",bbox_to_anchor=(.52,.065),ncol=2,frameon=False,fontsize=9)
        scope = source_label if settings["execution"]=="actual_neural_per_query" else "Analytic engineering fixture"
        started = sum(r["audited"] for r in base)
        fig.text(.09,.024,f"{scope} · {started}/{len(base)} runs audited · same action and audit evidence at all beta values",
                 fontsize=8.4,color="#526779")
        stem = f"v908_a79_audit_beta_{snr:g}dB_{scenario}_{method}"
        for ext in ("png","svg"):
            fig.savefig(folder/f"{stem}.{ext}",dpi=175,facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--no-figures",action="store_true")
    params = parser.parse_args()
    summarize_archive(params.archive,params.output,make_figure=not params.no_figures)
