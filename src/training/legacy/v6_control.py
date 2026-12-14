"""V6 empirical Safe BO over independently selected rate and receiver depth.

Every observation is a frozen-model measurement. Optimistic fantasies identify
possible expanders but never become observations. This is an empirical credible-
bound SafeOpt variant, not a Lipschitz or per-image safety theorem.
"""
from __future__ import annotations
import copy
import base64
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import time
from typing import Callable
import numpy as np
from v5_safe_bo import (validate_measurement, aggregate_measurements, _atomic_json,
                        _jsonable, METRICS)

VERSION = "v6_joint_rate_independent_receiver_empirical_bo_1"


@dataclass(frozen=True)
class JointAction:
    c: int
    mode: str
    depth: float

    def __post_init__(self):
        if int(self.c) != self.c or self.c <= 0:
            raise ValueError("c must be a positive integer payload channel count")
        if not self.mode or not self.mode.replace('_', '').isalnum():
            raise ValueError("mode must be a nonempty filename-safe alphanumeric identifier")
        if not math.isfinite(self.depth) or not 0 <= self.depth <= 1:
            raise ValueError("depth must be a normalized receiver-compute coordinate in [0,1]")

    @property
    def key(self):
        return f"c{int(self.c)}_{self.mode}"


@dataclass
class JointBOConfig:
    actions: tuple
    thresholds: tuple
    seed_actions: tuple
    seed_repeats: int = 4
    confidence_sigma: float = 3.2
    seed_confidence_sigma: float = 3.2
    length_scale: tuple = (.22, .55)
    output_scale: tuple = (4., .08, .8)
    prior_mean: tuple | None = None
    observation_sem_floor: tuple = (.03, .003, .015)
    metric_lower_bounds: tuple = (-30., 0., 0.)
    metric_upper_bounds: tuple = (100., 1., 1e6)
    latency_scope: str = "transceiver_processing"
    latency_cost_weight: float = .03
    rate_denominator: float = 96.
    include_controller_latency: bool = False
    seed: int = 20261022
    max_violations: int = 2
    min_rounds: int = 10
    convergence_width: float = .01
    threshold_provenance: dict | None = None
    prior_provenance: dict | None = None

    def __post_init__(self):
        self.actions = tuple(a if isinstance(a, JointAction) else JointAction(**a) for a in self.actions)
        if len(self.actions) < 2 or len({a.key for a in self.actions}) != len(self.actions):
            raise ValueError("joint domain needs at least two unique action keys")
        depths = {}
        for a in self.actions:
            if a.mode in depths and depths[a.mode] != a.depth:
                raise ValueError("one receiver mode must have one frozen depth coordinate")
            depths[a.mode] = a.depth
        self.thresholds = tuple(float(x) for x in self.thresholds)
        arrays = (self.thresholds, self.output_scale, self.observation_sem_floor,
                  self.metric_lower_bounds, self.metric_upper_bounds)
        if any(len(v) != 3 or not np.isfinite(v).all() for v in arrays):
            raise ValueError("all metric parameters need three finite values")
        if not 0 <= self.thresholds[1] <= 1 or self.thresholds[2] <= 0:
            raise ValueError("invalid accuracy or latency threshold")
        if min(self.output_scale) <= 0 or min(self.observation_sem_floor) <= 0:
            raise ValueError("positive output scales and SEM floors required")
        if np.any(np.asarray(self.metric_lower_bounds) >= np.asarray(self.metric_upper_bounds)):
            raise ValueError("invalid finite metric bounds")
        if len(self.length_scale) != 2 or not np.isfinite(self.length_scale).all() or min(self.length_scale) <= 0:
            raise ValueError("two positive finite ARD length scales required")
        scalars = (self.confidence_sigma, self.seed_confidence_sigma, self.latency_cost_weight,
                   self.rate_denominator, self.convergence_width)
        if not np.isfinite(scalars).all() or self.confidence_sigma < 1.96 or self.seed_confidence_sigma < self.confidence_sigma:
            raise ValueError("finite GP sigma >=1.96 and seed sigma >= GP sigma required")
        if self.latency_cost_weight < 0 or self.rate_denominator <= 0 or self.convergence_width < 0:
            raise ValueError("invalid objective or convergence parameters")
        if self.seed_repeats < 2 or self.max_violations < 1 or self.min_rounds < 0:
            raise ValueError("invalid repetitions, safety or round limit")
        self.seed_actions = tuple(str(a) for a in self.seed_actions)
        if (not 1 <= len(self.seed_actions) <= 2 or len(set(self.seed_actions)) != len(self.seed_actions)
                or any(key not in self.action_map for key in self.seed_actions)):
            raise ValueError("declare one or two domain seed keys before measurements")
        if self.latency_scope not in ("transceiver_processing", "end_to_end"):
            raise ValueError("explicit processing or end_to_end latency scope required")
        if self.include_controller_latency and self.latency_scope != "end_to_end":
            raise ValueError("controller latency can only enter an end_to_end constraint")
        if self.prior_mean is None:
            self.prior_mean = (self.thresholds[0] - 3., max(0., self.thresholds[1] - .08), self.thresholds[2] + .5)
        if len(self.prior_mean) != 3 or not np.isfinite(self.prior_mean).all():
            raise ValueError("prior_mean requires three finite values")
        if self.threshold_provenance is None:
            self.threshold_provenance = dict(source="user_predeclared", frozen_before_episode=True)
        if not self.threshold_provenance.get("frozen_before_episode", False):
            raise ValueError("thresholds must be frozen before episode")
        if self.prior_provenance is None:
            self.prior_provenance = dict(source="declared_prior", fitted_on_test=False)
        if self.prior_provenance.get("fitted_on_test", False):
            raise ValueError("test-fitted GP priors are forbidden")

    @property
    def action_map(self):
        return {a.key: a for a in self.actions}

    @property
    def keys(self):
        return tuple(a.key for a in self.actions)


def _validation_records(anchor_metrics):
    records = {}
    for key, value in anchor_metrics.items():
        entries = value if isinstance(value, list) else [value]
        if not entries:
            raise ValueError("empty validation anchor")
        for entry in entries:
            split = str(entry.get("provenance", {}).get("split", ""))
            if not split or "test" in split.lower():
                raise ValueError("only explicitly named non-test validation anchors allowed")
        records[str(key)] = aggregate_measurements(entries)
    return records


def fit_joint_prior(anchor_metrics, provenance=None):
    """Sparse gp_fit calibration, never injected as online observations."""
    records = _validation_records(anchor_metrics)
    if len(records) < 2:
        raise ValueError("at least two predeclared prior calibration anchors required")
    values = np.asarray([v["mean"] for v in records.values()])
    errors = np.asarray([v["sem"] for v in records.values()])
    return dict(prior_mean=np.median(values, axis=0).tolist(),
                output_scale=np.maximum(np.ptp(values, axis=0) / 2 + 2 * np.median(errors, axis=0),
                                        (2., .04, .08)).tolist(),
                prior_provenance=dict(source="sparse_gp_fit_validation_anchors", fitted_on_test=False,
                                      calibration_actions=list(records), records=records, extra=provenance or {}))


def freeze_joint_diagnostic_thresholds(anchor_metrics, strict_thresholds, target_action,
                                       confidence_sigma=3.2, quality_slack=(.25, .01),
                                       latency_anchor=None, latency_slack_ms=.2, provenance=None):
    """Freeze diagnostic constraints from predeclared, named gp_fit anchors.

    Latency stays strict unless a latency_anchor is explicitly declared. This
    may produce no feasible seed or no expansion; those results remain visible.
    """
    records = _validation_records(anchor_metrics)
    if len(records) < 2 or target_action not in records:
        raise ValueError("at least two anchors and a predeclared target_action required")
    if latency_anchor is not None and latency_anchor not in records:
        raise ValueError("latency_anchor must be a predeclared sparse anchor")
    strict = np.asarray(strict_thresholds, dtype=float)
    if strict.shape != (3,) or not np.isfinite(strict).all() or not 0 <= strict[1] <= 1 or strict[2] <= 0:
        raise ValueError("three finite valid strict thresholds required")
    if (len(quality_slack) != 2 or not np.isfinite([confidence_sigma, *quality_slack, latency_slack_ms]).all()
            or confidence_sigma < 1.96 or min(quality_slack) < 0 or latency_slack_ms < 0):
        raise ValueError("invalid confidence or diagnostic slack")
    target = records[target_action]
    lower = np.asarray(target["mean"]) - confidence_sigma * np.asarray(target["sem"])
    frozen = strict.copy()
    frozen[:2] = np.minimum(strict[:2], lower[:2] - np.asarray(quality_slack))
    frozen[1] = max(0., frozen[1])
    if latency_anchor is not None:
        budget = records[latency_anchor]
        frozen[2] = max(strict[2], budget["mean"][2] + confidence_sigma * budget["sem"][2] + latency_slack_ms)
    return dict(thresholds=frozen.tolist(), strict_thresholds=strict.tolist(),
                label="calibrated_diagnostic", frozen_before_episode=True,
                exact_paper_reproduction=False, target_action=target_action, latency_anchor=latency_anchor,
                calibration_actions=list(records), calibration_records=records,
                confidence_sigma=confidence_sigma, provenance=provenance or {},
                rule="predeclared quality-anchor LCB minus slack; optional latency-anchor UCB plus slack",
                warning="Diagnostic thresholds do not establish paper attainment or guarantee expansion.")


class JointMetricGP:
    """Three heteroscedastic ARD Matérn-5/2 GPs over rate and receiver depth."""
    def __init__(self, config):
        self.config = config
        self.features = np.asarray([(a.c / max(x.c for x in config.actions), a.depth) for a in config.actions])
        scaled = (self.features[:, None, :] - self.features[None, :, :]) / np.asarray(config.length_scale)
        z = math.sqrt(5.) * np.sqrt(np.sum(scaled ** 2, axis=-1))
        self.kernel = (1 + z + z ** 2 / 3) * np.exp(-z)
        self.scale = np.asarray(config.output_scale, dtype=float)
        self.offset = np.asarray(config.prior_mean, dtype=float)
        self.indices = {key: i for i, key in enumerate(config.keys)}

    def posterior(self, observations):
        n = len(self.config.actions)
        mean = np.repeat(self.offset[None, :], n, axis=0)
        covariance = np.repeat(self.kernel[None, :, :], 3, axis=0)
        if observations:
            indices = np.asarray([self.indices[o["action"]] for o in observations])
            values = np.asarray([o["measurement"]["mean"] for o in observations])
            sem = np.maximum(np.asarray([o["measurement"]["sem"] for o in observations]), self.config.observation_sem_floor)
            normalized = (values - self.offset) / self.scale
            cross = self.kernel[:, indices]
            for metric in range(3):
                matrix = self.kernel[np.ix_(indices, indices)].copy()
                matrix.flat[::len(indices) + 1] += (sem[:, metric] / self.scale[metric]) ** 2 + 1e-9
                chol = np.linalg.cholesky(matrix)
                alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, normalized[:, metric]))
                mean[:, metric] += self.scale[metric] * (cross @ alpha)
                projected = np.linalg.solve(chol, cross.T)
                covariance[metric] -= projected.T @ projected
        covariance *= self.scale[:, None, None] ** 2
        variance = np.maximum(np.stack([np.diag(v) for v in covariance], axis=1), 0)
        return mean, variance, covariance


class JointSafeBOEpisode:
    def __init__(self, config, context, evaluator: Callable, output_dir):
        self.config = copy.deepcopy(config)
        self.context = copy.deepcopy(context)
        for key in ("channel", "snr_db", "source_cohort", "latency_scope"):
            if key not in self.context:
                raise ValueError("fixed context requires " + key)
        if self.context["latency_scope"] != config.latency_scope:
            raise ValueError("context latency scope mismatch")
        if not math.isfinite(float(self.context["snr_db"])):
            raise ValueError("context SNR must be finite")
        self.evaluator = evaluator
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / "episode_state.json"
        self.spec = dict(version=VERSION, config=asdict(self.config), context=self.context)
        self.fingerprint = hashlib.sha256(json.dumps(self.spec, default=_jsonable, sort_keys=True).encode()).hexdigest()
        self.gp = JointMetricGP(self.config)
        self.rng = np.random.default_rng(config.seed)
        self.state = dict(fingerprint=self.fingerprint, spec=self.spec, status="needs_seed",
                          observations=[], seed_attempts=[], seed_action=None, rows=[], snapshots=[],
                          violations=0, recovery_required=False, pending=None, seed_pending=None,
                          rng=self.rng.bit_generator.state)
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved["fingerprint"] != self.fingerprint:
                raise ValueError("model/context/config changed; use a new episode directory")
            self.state = saved
            self.rng.bit_generator.state = saved["rng"]

    def save(self):
        self.state["rng"] = self.rng.bit_generator.state
        _atomic_json(self.path, self.state)

    def _measurement(self, value, decision_ms=0.):
        value = validate_measurement(value)
        p = value["provenance"]
        if p.get("latency_scope") != self.config.latency_scope:
            raise ValueError("measurement latency scope mismatch")
        for key in ("channel", "source_cohort"):
            if p.get(key) != self.context[key]:
                raise ValueError("measurement fixed context mismatch: " + key)
        if p.get("snr_db") is None or not math.isfinite(float(p["snr_db"])) or abs(float(p["snr_db"]) - float(self.context["snr_db"])) > 1e-8:
            raise ValueError("measurement fixed SNR mismatch")
        split = str(p.get("split", ""))
        if not split or "test" in split.lower():
            raise ValueError("controller observations require a named non-test split")
        if self.config.include_controller_latency:
            value["mean"][2] += decision_ms / value["n"]
            p["controller_ms_amortized"] = decision_ms / value["n"]
        m = np.asarray(value["mean"])
        if (m < self.config.metric_lower_bounds).any() or (m > self.config.metric_upper_bounds).any():
            raise ValueError("measurement outside declared metric bounds")
        return value

    def _bounds(self, mean, variance, sigma=None):
        width = (self.config.confidence_sigma if sigma is None else sigma) * np.sqrt(np.maximum(variance, 0))
        return (np.clip(mean - width, self.config.metric_lower_bounds, self.config.metric_upper_bounds),
                np.clip(mean + width, self.config.metric_lower_bounds, self.config.metric_upper_bounds))

    def _safe(self, lower, upper):
        p, a, t = self.config.thresholds
        return (lower[..., 0] >= p) & (lower[..., 1] >= a) & (upper[..., 2] <= t)

    def _stop(self, callback, resume_status):
        if callback is not None and bool(callback()):
            self.state.update(status="interrupted", resume_status=resume_status)
            self.save()
            return True
        return False

    def certify_seed(self, validation_evaluator, stop_callback=None):
        if self.state["status"] != "needs_seed":
            return self.state["seed_action"] is not None
        for key in self.config.seed_actions:
            attempts = [v for v in self.state["seed_attempts"] if v["action"] == key]
            for repeat in range(len(attempts), self.config.seed_repeats):
                if self._stop(stop_callback, "needs_seed"):
                    return False
                pending = self.state["seed_pending"]
                if pending is None:
                    pending = dict(action=key, repeat=repeat, seed=int(self.rng.integers(1, 2 ** 31 - 1)))
                    self.state["seed_pending"] = pending
                    self.save()
                elif pending["action"] != key or pending["repeat"] != repeat:
                    raise ValueError("seed checkpoint pending state mismatch")
                value = self._measurement(validation_evaluator(key, pending["seed"]))
                attempt = dict(**pending, measurement=value)
                self.state["seed_attempts"].append(attempt)
                attempts.append(attempt)
                self.state["seed_pending"] = None
                self.save()
            aggregate = aggregate_measurements([v["measurement"] for v in attempts])
            error = np.maximum(aggregate["sem"], self.config.observation_sem_floor)
            lower, upper = self._bounds(np.asarray(aggregate["mean"]), error ** 2, self.config.seed_confidence_sigma)
            if bool(self._safe(lower, upper)):
                self.state.update(seed_action=key, status="running")
                self.state["seed_certificate"] = dict(action=key, measurement=aggregate,
                                                       lower=lower.tolist(), upper=upper.tolist(),
                                                       claim="empirical validation cohort mean confidence only")
                self.state["observations"].append(dict(action=key, source="seed_validation", measurement=aggregate))
                self.save()
                return True
        self.state["status"] = "seed_infeasible"
        self.save()
        return False

    def posterior_snapshot(self):
        mean, variance, covariance = self.gp.posterior(self.state["observations"])
        lower, upper = self._bounds(mean, variance)
        safe = self._safe(lower, upper)
        rates = np.asarray([a.c / self.config.rate_denominator for a in self.config.actions])
        cost_lower = rates + self.config.latency_cost_weight * lower[:, 2]
        cost_upper = rates + self.config.latency_cost_weight * upper[:, 2]
        minimizers = safe & (cost_lower <= cost_upper[safe].min() + 1e-12) if safe.any() else safe.copy()
        expanders = np.zeros(len(safe), dtype=bool)
        possible = np.zeros(len(safe), dtype=int)
        for index in np.flatnonzero(safe):
            optimistic = np.array([upper[index, 0], upper[index, 1], lower[index, 2]])
            fm, fv = mean.copy(), variance.copy()
            for metric in range(3):
                denominator = variance[index, metric] + self.config.observation_sem_floor[metric] ** 2
                coupling = covariance[metric, :, index]
                fm[:, metric] += coupling / denominator * (optimistic[metric] - mean[index, metric])
                fv[:, metric] -= coupling ** 2 / denominator
            fl, fu = self._bounds(fm, fv)
            possible[index] = int((self._safe(fl, fu) & ~safe).sum())
            expanders[index] = possible[index] > 0
        width = np.max((upper - lower) / self.config.output_scale, axis=1)
        return dict(round=len(self.state["rows"]), actions=[asdict(a) | dict(key=a.key) for a in self.config.actions],
                    keys=list(self.config.keys), mean=mean.tolist(), variance=variance.tolist(),
                    lower=lower.tolist(), upper=upper.tolist(), safe=safe.tolist(),
                    expanders=expanders.tolist(), potential_minimizers=minimizers.tolist(),
                    possible_expansions=possible.tolist(), normalized_width=width.tolist(),
                    cost_lower=cost_lower.tolist(), cost_upper=cost_upper.tolist(),
                    queried_actions=[v["action"] for v in self.state["observations"]],
                    actual_observations=len(self.state["observations"]),
                    algorithm="joint_credible_bound_safeopt_without_Lipschitz_theorem")

    def decide(self):
        snap = self.posterior_snapshot()
        safe = np.asarray(snap["safe"])
        if not safe.any():
            return None, "no_gp_certified_safe_action", snap
        if self.state["recovery_required"]:
            index = self.config.keys.index(self.state["seed_action"])
            if not safe[index]:
                return None, "recovery_seed_no_longer_gp_certified", snap
            return index, "recover_at_verified_seed", snap
        expanders = np.asarray(snap["expanders"])
        candidates = safe & (expanders | np.asarray(snap["potential_minimizers"]))
        width = np.asarray(snap["normalized_width"])
        if len(self.state["rows"]) >= self.config.min_rounds and not expanders.any() and width[candidates].max(initial=0) <= self.config.convergence_width:
            return None, "posterior_converged_no_expander", snap
        indices = np.flatnonzero(candidates)
        index = max(indices, key=lambda j: (width[j], -snap["cost_lower"][j]))
        return int(index), ("safe_expander_max_uncertainty" if expanders[index] else "safe_minimizer_max_uncertainty"), snap

    def run(self, rounds, validation_evaluator=None, stop_callback=None, round_callback=None):
        if int(rounds) != rounds or rounds < 0:
            raise ValueError("round budget must be a nonnegative integer")
        if self.state["status"] == "interrupted":
            self.state["status"] = self.state.pop("resume_status")
        if self.state["status"] == "round_budget_reached" and len(self.state["rows"]) < rounds:
            self.state["status"] = "running"
        if self.state["status"] == "needs_seed":
            if validation_evaluator is None:
                raise ValueError("seed certification requires an explicit validation evaluator")
            self.certify_seed(validation_evaluator, stop_callback)
        if self.state["status"] != "running":
            self.export()
            return self.summary()
        for _ in range(len(self.state["rows"]), int(rounds)):
            if self._stop(stop_callback, "running"):
                break
            pending = self.state["pending"]
            if pending is None:
                start = time.perf_counter()
                index, reason, snap = self.decide()
                decision_ms = 1000 * (time.perf_counter() - start)
                if index is None:
                    self.state["status"] = reason
                    self.state["snapshots"].append(snap)
                    self.save()
                    break
                pending = dict(index=index, action=self.config.keys[index], reason=reason, snapshot=snap,
                               seed=int(self.rng.integers(1, 2 ** 31 - 1)), decision_ms=decision_ms)
                self.state["pending"] = pending
                self.save()
            value = self._measurement(self.evaluator(pending["action"], pending["seed"]), pending["decision_ms"])
            action = self.config.action_map[pending["action"]]
            m = np.asarray(value["mean"])
            bad = [bool(m[0] < self.config.thresholds[0]), bool(m[1] < self.config.thresholds[1]), bool(m[2] > self.config.thresholds[2])]
            self.state["observations"].append(dict(action=action.key, source="online_actual", measurement_seed=pending["seed"], measurement=value))
            after = self.posterior_snapshot()
            snap, index = pending["snapshot"], pending["index"]
            bs, ats = np.asarray(snap["safe"]), np.asarray(after["safe"])
            row = dict(round=len(self.state["rows"]) + 1, action=action.key, c=action.c, mode=action.mode,
                       depth=action.depth, payload_rate=action.c / self.config.rate_denominator,
                       psnr_db=m[0], accuracy=m[1], latency_ms=m[2],
                       objective_cost=action.c / self.config.rate_denominator + self.config.latency_cost_weight * m[2],
                       decision_ms=pending["decision_ms"], measurement_seed=pending["seed"], reason=pending["reason"],
                       selected_gp_safe=bool(bs[index]), selected_expander=bool(snap["expanders"][index]),
                       safe_count_before=int(bs.sum()), safe_count_after=int(ats.sum()),
                       newly_safe_actions=[self.config.keys[i] for i in np.flatnonzero(ats & ~bs)],
                       removed_safe_actions=[self.config.keys[i] for i in np.flatnonzero(bs & ~ats)],
                       measured_violation=any(bad), psnr_violation=bad[0], accuracy_violation=bad[1], latency_violation=bad[2],
                       selected_normalized_width=snap["normalized_width"][index], measurement_n=value["n"])
            self.state["rows"].append(row)
            snap.update(selected_action=action.key, selected_index=index, reason=pending["reason"])
            self.state["snapshots"].append(snap)
            recovering = self.state["recovery_required"]
            self.state["recovery_required"] = any(bad)
            if any(bad):
                self.state["violations"] += 1
                if recovering or self.state["violations"] >= self.config.max_violations:
                    self.state["status"] = "aborted_measured_safety_violation"
            self.state["pending"] = None
            self.save()
            if round_callback is not None:
                round_callback(copy.deepcopy(row))
            if self.state["status"] != "running":
                break
        if self.state["status"] == "running" and len(self.state["rows"]) >= rounds:
            self.state["status"] = "round_budget_reached"
            self.save()
        self.export()
        return self.summary()

    @property
    def rows(self):
        return copy.deepcopy(self.state["rows"])

    @property
    def snapshots(self):
        return copy.deepcopy(self.state["snapshots"])

    def recommend_action(self):
        if not self.state["observations"] or self.state["status"].startswith("aborted") or self.state["recovery_required"]:
            return None
        snap = self.posterior_snapshot()
        indices = np.flatnonzero(snap["safe"])
        if not len(indices):
            return None
        costs = np.asarray([a.c / self.config.rate_denominator for a in self.config.actions]) + self.config.latency_cost_weight * np.asarray(snap["mean"])[:, 2]
        return self.config.keys[int(indices[np.argmin(costs[indices])])]

    def summary(self):
        rows = self.state["rows"]
        return dict(status=self.state["status"], rounds=len(rows), seed_action=self.state["seed_action"],
                    recommended_action=self.recommend_action(), seed_certified=self.state["seed_action"] is not None,
                    measured_violations=self.state["violations"], unique_online_actions=len({r["action"] for r in rows}),
                    initial_safe_count=rows[0]["safe_count_before"] if rows else 0,
                    final_safe_count=rows[-1]["safe_count_after"] if rows else 0,
                    added_safe_actions=sum(len(r["newly_safe_actions"]) for r in rows),
                    safe_set_is_forced_monotone=False, actual_measurements_only=True,
                    sparse_prior_anchors_are_online_observations=False, exact_paper_reproduction=False,
                    threshold_provenance=self.config.threshold_provenance, context=self.context,
                    search_domain="joint payload c and independently chosen receiver depth mode",
                    objective="payload_rate + latency_cost_weight * measured_latency_ms",
                    safety_claim="Empirical cohort-mean GP credible bounds; no global or per-image guarantee.",
                    expansion_claim="Measured-posterior expansion only; infeasibility and frontier exhaustion retained.")

    def export(self):
        _atomic_json(self.output_dir / "summary.json", self.summary())
        _atomic_json(self.output_dir / "snapshots.json", self.state["snapshots"])
        if self.state["rows"]:
            with (self.output_dir / "queries.csv").open("w", newline="", encoding="utf-8") as h:
                writer = csv.DictWriter(h, fieldnames=list(self.state["rows"][0]))
                writer.writeheader()
                writer.writerows(self.state["rows"])

    def render(self, animate=False, max_frames=40):
        """Export actual query charts and the two-dimensional safe frontier."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.export()
        modes = list(dict.fromkeys(a.mode for a in self.config.actions))
        rates = sorted({a.c for a in self.config.actions})
        label = "ANALYTIC ONLY - NOT CIFAR" if "ANALYTIC" in str(self.context["channel"]).upper() else "Frozen-model cohort measurements"
        rows = self.state["rows"]
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        if rows:
            r = np.asarray([v["round"] for v in rows])
            for axis, metric, threshold in zip(axes[:3], ("psnr_db", "accuracy", "latency_ms"), self.config.thresholds):
                axis.plot(r, [v[metric] for v in rows], marker=".")
                axis.axhline(threshold, color="tab:red", linestyle="--", label="Frozen constraint")
                axis.set_ylabel(metric)
                axis.legend(loc="best")
            axes[3].step(r, [v["safe_count_after"] for v in rows], where="post", label="GP-certified safe pairs")
            axes[3].set_ylabel("Safe pair count")
            axes[3].legend()
        else:
            for axis in axes:
                axis.text(.5, .5, self.state["status"], transform=axis.transAxes, ha="center")
        for axis in axes:
            axis.grid(alpha=.2)
        axes[-1].set_xlabel("Actual controller round")
        fig.suptitle(label + " | " + self.state["status"])
        fig.tight_layout()
        fig.savefig(self.output_dir / "measured_control.png", dpi=150)
        plt.close(fig)
        snaps = self.state["snapshots"]
        if snaps:
            select = sorted(set([0, len(snaps) // 3, 2 * len(snaps) // 3, len(snaps) - 1]))
            fig, axes = plt.subplots(len(select), 1, figsize=(12, 2.8 * len(select)), squeeze=False)
            for axis, k in zip(axes[:, 0], select):
                snap = snaps[k]
                for i, action in enumerate(self.config.actions):
                    x, y = action.c / self.config.rate_denominator, modes.index(action.mode)
                    color = "tab:green" if snap["safe"][i] else "lightgray"
                    axis.scatter(x, y, c=color, s=55)
                    if snap["expanders"][i]:
                        axis.scatter(x, y, marker="x", c="tab:orange", s=80)
                if "selected_action" in snap:
                    a = self.config.action_map[snap["selected_action"]]
                    axis.scatter(a.c / self.config.rate_denominator, modes.index(a.mode), marker="*", c="tab:blue", s=180)
                axis.set_yticks(range(len(modes)), labels=modes)
                axis.set_title(f"Before round {snap['round'] + 1}: safe={sum(snap['safe'])}; green=safe, orange x=expander, blue star=query")
                axis.set_xlim(min(rates) / self.config.rate_denominator - .01, max(rates) / self.config.rate_denominator + .01)
                axis.set_ylim(-.5, len(modes) - .5)
                axis.grid(alpha=.2)
            axes[-1, 0].set_xlabel("Payload ratio c/96")
            fig.suptitle(label)
            fig.tight_layout()
            fig.savefig(self.output_dir / "joint_safe_frontier.png", dpi=150)
            plt.close(fig)
            if animate:
                from PIL import Image
                encoded, frames = [], []
                indices = np.unique(np.linspace(0, len(snaps) - 1, min(len(snaps), max(1, int(max_frames))), dtype=int))
                for k in indices:
                    snap = snaps[int(k)]
                    fig, axes = plt.subplots(2, 1, figsize=(10, 5), gridspec_kw={'height_ratios': [2, 1]})
                    axis = axes[0]
                    for i, action in enumerate(self.config.actions):
                        x, y = action.c / self.config.rate_denominator, modes.index(action.mode)
                        axis.scatter(x, y, color='tab:green' if snap['safe'][i] else 'lightgray', s=55)
                        if snap['expanders'][i]:
                            axis.scatter(x, y, marker='x', color='tab:orange', s=75)
                    if 'selected_action' in snap:
                        a = self.config.action_map[snap['selected_action']]
                        axis.scatter(a.c / self.config.rate_denominator, modes.index(a.mode), marker='*', color='tab:blue', s=200)
                    axis.set_yticks(range(len(modes)), labels=modes)
                    axis.set_ylim(-.5, len(modes) - .5)
                    axis.set_xlim(min(rates) / self.config.rate_denominator - .01, max(rates) / self.config.rate_denominator + .01)
                    axis.set_xlabel('Payload ratio c/96')
                    axis.set_title(f"Before query {snap['round'] + 1}: safe pairs={sum(snap['safe'])}; green=safe, orange x=expander, blue star=query")
                    history = rows[:int(snap['round'])]
                    if history:
                        axes[1].step([r['round'] for r in history], [r['safe_count_after'] for r in history], where='post')
                    axes[1].set_xlim(0, max(1, len(rows)))
                    axes[1].set_ylim(0, len(self.config.actions))
                    axes[1].set_ylabel('GP-safe pairs')
                    axes[1].set_xlabel('Completed actual measurements')
                    for axis in axes:
                        axis.grid(alpha=.2)
                    fig.suptitle(label)
                    fig.tight_layout()
                    buffer = io.BytesIO()
                    fig.savefig(buffer, format='png', dpi=100)
                    plt.close(fig)
                    encoded.append(base64.b64encode(buffer.getvalue()).decode('ascii'))
                    buffer.seek(0)
                    frames.append(Image.open(buffer).convert('RGB'))
                frames[0].save(self.output_dir / 'joint_safe_expansion.gif', save_all=True,
                               append_images=frames[1:], duration=350, loop=0)
                # A self-contained local slider uses exactly the same actual snapshots.
                html = """<!doctype html><meta charset="utf-8"><title>Joint empirical Safe BO</title>
<style>body{font-family:Arial;background:#fafafa;margin:24px}img{max-width:100%}input{width:70%}</style>
<h2>Joint payload / receiver-depth Safe BO</h2><p>Green: GP-certified safe; gray: uncertified. Expansion is not forced.</p>
<button id="play">Play / pause</button> <input id="slider" type="range" min="0" value="0"><span id="position"></span>
<br><img id="frame"><script>const frames=__FRAMES__;const slider=document.getElementById('slider');
slider.max=frames.length-1;function show(){document.getElementById('frame').src='data:image/png;base64,'+frames[+slider.value];
document.getElementById('position').textContent=' '+(+slider.value+1)+' / '+frames.length;}slider.oninput=show;
let timer=null;document.getElementById('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;}else{
timer=setInterval(()=>{slider.value=(+slider.value+1)%frames.length;show();},400);}};show();</script>"""
                (self.output_dir / 'joint_safe_expansion.html').write_text(html.replace('__FRAMES__', json.dumps(encoded)), encoding='utf-8')
        return self.summary()
