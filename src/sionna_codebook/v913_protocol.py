"""Paired development and confirmation at one fixed QoS for all SNRs."""

from collections import defaultdict
from itertools import product
from statistics import mean
from types import SimpleNamespace

from v76_io import file_sha, fingerprint, read
from v905_online import OnlineView
from v905_study import configure_profiles, plan
from v909_matrix import case_id
from v910_plot import csv_rows


SNRS = (10., 15., 20.)
THRESHOLDS = (31., .77, 100.)
BASELINE = "P32_A28"
BETAS = {case_id(p, a): (p, a) for p, a in product((3.2, 2.4), (3.2, 2.8, 2.4))}
STATIONARY = ("stationary_awgn", "stationary_rayleigh")
DEVELOPMENT = (*STATIONARY, "awgn_to_rayleigh")
CONFIRMATION = (*DEVELOPMENT, "channel_roundtrip")
VIOLATIONS = ("raw_violation", "psnr_violation", "accuracy_violation", "latency_violation")


class PairedView(OnlineView):
    """Share noise only within each stage/SNR/scenario/replicate."""

    def __init__(self, backend, snr, job, guards):
        super().__init__(backend, snr, job, guards)
        self.pair = ['v913 common QoS', job['stage'], job['seed'], snr, job['scenario'], job['replicate']]

    def audit(self, context, key, thresholds):
        if self.job['stage'] != 'confirmation':
            raise RuntimeError('Independent audit access is restricted to confirmation')
        return super().audit(context, key, thresholds)


def build_jobs(args, stage, beta_cases):
    development = stage == "development"
    settings = SimpleNamespace(**vars(args))
    settings.profiles = ["P31_A77"]
    settings.psnr_thresholds = "31"
    settings.acc_thresholds = "77"
    settings.delay_ms = THRESHOLDS[2]
    settings.scenarios = DEVELOPMENT if development else CONFIRMATION
    settings.runs = args.development_runs if development else args.runs
    settings.pre_rounds = args.dev_pre_rounds if development else args.pre_rounds
    settings.post_rounds = args.dev_post_rounds if development else args.post_rounds
    settings.seed = args.seed if development else args.seed + 100_000
    settings.finishers = ["local24"]
    configure_profiles(settings)
    jobs = []
    for job in plan(settings):
        if job["scenario"] in STATIONARY and job["method"] == "reset":
            continue
        for case in beta_cases:
            psnr, acc = BETAS[case]
            margins = dict(operating_psnr_beta=psnr, operating_accuracy_beta=acc)
            jobs.append(dict(job, stage=stage, beta_case=case, online_psnr_beta=psnr, online_acc_beta=acc,
                             candidate=dict(job["candidate"], **margins), stability=dict(job["stability"], **margins),
                             record_snapshots=not development and job["replicate"] == 0))
    return jobs


def truth(value):
    return str(value).lower() in ("true", "1")


def iter_traces(stage_dir):
    jobs = {fingerprint(job)[:16]: job for job in read(stage_dir / "plan.json")}
    files = {path.parent.name: path for path in (stage_dir / "traces").glob("*/summary.json")}
    if files.keys() != jobs.keys():
        raise RuntimeError(f"Trace completion differs from the locked plan: {stage_dir}")
    paired = {}
    for trace_id, job in jobs.items():
        path = files[trace_id]
        summary = read(path)
        fields = ("stage", "scenario", "snr", "profile", "beta_case", "replicate", "schedule", "method", "thresholds")
        if any(summary[f] != job[f] for f in fields) or tuple(summary["thresholds"]) != THRESHOLDS:
            raise RuntimeError(f"Trace metadata differs from the common-QoS plan: {path}")
        rounds = csv_rows(path.with_name("rounds.csv")) if summary["rounds"] else []
        if len(rounds) != summary["rounds"]:
            raise RuntimeError(f"Unexpected trace length: {path}")
        pair_id = (job["snr"], job["scenario"], job["replicate"])
        if rounds:
            stream = [(r["round"], r["context_for_audit_only"], r["randomness_key"]) for r in rounds]
            old = paired.setdefault(pair_id, stream)
            overlap = min(len(stream), len(old))
            if stream[:overlap] != old[:overlap]:
                raise RuntimeError(f"Different randomness in paired policies: {pair_id}")
        yield path, summary, rounds


def trace_metrics(summary, rounds):
    window = rounds[-20:]
    result = dict(trace_id=summary["trace_id"], snr=summary["snr"], scenario=summary["scenario"],
                  method=summary["method"], replicate=summary["replicate"], beta_case=summary["beta_case"],
                  status=summary["status"], rounds=len(rounds), started=bool(rounds),
                  completed=summary["status"] == "completed",
                  tail_R=mean(float(v["query_r"]) for v in window) if window else None)
    for field in VIOLATIONS:
        result[field + "s"] = sum(truth(v[field]) for v in rounds)
    result["post_shift_violations"] = sum(truth(v["raw_violation"]) for v in rounds[summary["schedule"][0][0]:])
    return result


def development_results(stage_dir):
    records, summary_hashes = [], {}
    for path, summary, rounds in iter_traces(stage_dir):
        if summary["stage"] != "development" or summary.get("audit_accessed") or summary.get("completion_queries", 0):
            raise RuntimeError("Development received terminal or independent audit measurements")
        records.append(trace_metrics(summary, rounds))
        summary_hashes[summary["trace_id"]] = dict(summary_sha256=file_sha(path),
            rounds_sha256=file_sha(path.with_name("rounds.csv")) if rounds else None)
    return records, summary_hashes


def compare_beta_cases(records):
    """Rank only complete paired evidence and measured violations."""
    buckets = defaultdict(dict)
    for r in records:
        key = (r["snr"], r["scenario"], r["method"], r["replicate"])
        if key in buckets[r["beta_case"]]:
            raise ValueError(f"Duplicate beta comparison trial: {key}")
        buckets[r["beta_case"]][key] = r
    baseline = buckets[BASELINE]
    if not baseline:
        raise ValueError("Missing the original operating beta baseline")
    groups = {key[:3] for key in baseline}
    violation_fields = tuple(field + "s" for field in VIOLATIONS) + ("post_shift_violations",)
    result = []
    for case, candidates in sorted(buckets.items()):
        if candidates.keys() != baseline.keys():
            raise ValueError(f"Unpaired beta case: {case}")
        lost = sum(baseline[k]["completed"] and not r["completed"] for k, r in candidates.items())
        increases = sum(any(sum(candidates[k][field] for k in baseline if k[:3] == group) >
                            sum(baseline[k][field] for k in baseline if k[:3] == group)
                            for field in violation_fields) for group in groups)
        tails = [r["tail_R"] for r in candidates.values() if r["completed"]]
        tails_10 = [r["tail_R"] for r in candidates.values() if r["completed"] and r["snr"] == 10]
        result.append(dict(beta_case=case, psnr_beta=BETAS[case][0], acc_beta=BETAS[case][1],
            planned=len(candidates), started=sum(r["started"] for r in candidates.values()), completed=len(tails),
            completed_10db=len(tails_10), paired_completion_losses=lost, groups_with_more_violations=increases,
            raw_violations=sum(r["raw_violations"] for r in candidates.values()),
            mean_tail_R=mean(tails) if tails else None, mean_tail_R_10db=mean(tails_10) if tails_10 else None,
            eligible=not lost and not increases))
    score = lambda r: (-r["completed"], r["mean_tail_R"] if r["mean_tail_R"] is not None else 1.,
                       r["mean_tail_R_10db"] if r["mean_tail_R_10db"] is not None else 1.,
                       r["raw_violations"], r["beta_case"] != BASELINE, r["beta_case"])
    chosen = min((r for r in result if r["eligible"]), key=score)
    return chosen, result
