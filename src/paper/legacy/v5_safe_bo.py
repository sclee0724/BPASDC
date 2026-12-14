"""Finite-domain, fixed-context empirical Safe BO for measured JSCC metrics.

This is a GP credible-bound SafeOpt-style variant, WITHOUT a Lipschitz safety
theorem. Posterior bounds, a validation-certified seed and an optimistic fantasy
identify admissible queries and potential expanders. Fantasies are never training
observations. In particular the module neither evaluates the unqueried decision
grid nor assumes that a high rate is safe. Contexts (SNR/channel/source cohort)
must be held fixed within an episode; launch a separate episode after a shift.

Evaluator protocol: evaluator(action, measurement_seed) -> dictionary containing
mean=[mean-image PSNR dB, top-1 fraction, chosen latency ms], sem=[three standard
errors], n=number of images, provenance={split, source_cohort, channel, snr_db,
latency_scope, ...}. Every call
must use actual frozen-model inference, with fresh channel randomness determined
by measurement_seed. The latency scope is explicit: transceiver_processing or
end_to_end. Controller decision time is separately recorded; it is NOT added to
paper processing latency by default. These are constraints on empirical cohort
means, not per-image or every-fading-realization guarantees.

References: https://proceedings.mlr.press/v37/sui15.html
"""
from __future__ import annotations

import base64
import copy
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


METRICS = ("psnr_db", "accuracy", "latency_ms")
VERSION = "v5_empirical_fixed_context_safe_bo_1"


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, default=_jsonable, indent=2,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def validate_measurement(value):
    """Reject malformed, nonfinite and impossible observations before GP update."""
    result = copy.deepcopy(value)
    mean = np.asarray(result["mean"], dtype=float)
    sem = np.asarray(result["sem"], dtype=float)
    if mean.shape != (3,) or sem.shape != (3,):
        raise ValueError("mean and sem must contain exactly three metrics")
    if not np.isfinite(mean).all() or not np.isfinite(sem).all() or (sem < 0).any():
        raise ValueError("measurement must be finite with nonnegative standard errors")
    if not 0 <= mean[1] <= 1 or mean[2] < 0:
        raise ValueError("accuracy must be a fraction and latency nonnegative")
    if int(result.get("n", 0)) < 2:
        raise ValueError("measurement must state n >= 2")
    if not isinstance(result.get("provenance"), dict):
        raise ValueError("measurement requires provenance dictionary")
    result.update(mean=mean.tolist(), sem=sem.tolist(), n=int(result["n"]))
    # This also rejects non-serializable provenance before checkpointing.
    json.dumps(result, default=_jsonable, allow_nan=False)
    return result


def aggregate_measurements(measurements):
    """Combine independent cohort repetitions; retain between-repeat variation.

    Both reported within-cohort SEM and repeat-mean SEM contribute. This is
    intentionally conservative; it is not a distribution-free confidence bound.
    """
    values = [validate_measurement(v) for v in measurements]
    if not values:
        raise ValueError("at least one measurement is required")
    means = np.asarray([v["mean"] for v in values])
    errors = np.asarray([v["sem"] for v in values])
    weights = np.asarray([v["n"] for v in values], dtype=float)
    weights /= weights.sum()
    within = np.sum(weights[:, None] ** 2 * errors ** 2, axis=0)
    between = means.var(axis=0, ddof=1) / len(values) if len(values) > 1 else 0.
    return dict(mean=np.sum(weights[:, None] * means, axis=0).tolist(),
                sem=np.sqrt(within + between).tolist(), n=sum(v["n"] for v in values),
                provenance=dict(repetitions=len(values), components=[v["provenance"] for v in values]))


def freeze_diagnostic_thresholds(validation_anchor_metrics, strict_thresholds,
                                  target_action=None, confidence_sigma=3.2,
                                  quality_slack=(.25, .01), latency_slack_ms=.2,
                                  provenance=None):
    """Freeze an explicitly diagnostic study using sparse validation anchors.

    Inputs map predeclared actions (e.g. 12/24/48) to measurements or lists of
    independent measurements. The middle predeclared anchor is the default
    target, selected by action ordering, never by test outcomes. Relaxation may
    yield no frontier or no seed; those outcomes must be reported honestly.
    The returned thresholds are distinct from a strict paper-quality study.
    """
    actions = sorted(float(a) for a in validation_anchor_metrics)
    if len(actions) < 2:
        raise ValueError("diagnostic calibration requires at least two sparse anchors")
    if (not np.isfinite([confidence_sigma, *quality_slack, latency_slack_ms]).all()
            or confidence_sigma < 1.96 or min(quality_slack) < 0 or latency_slack_ms < 0):
        raise ValueError("diagnostic confidence/slack must be finite, conservative and nonnegative")
    if target_action is None:
        target_action = actions[len(actions) // 2]
    target_action = float(target_action)
    if target_action not in actions:
        raise ValueError("target_action must be a predeclared validation anchor")
    records = {}
    for action, value in validation_anchor_metrics.items():
        entries = value if isinstance(value, list) else [value]
        records[float(action)] = aggregate_measurements(entries)
        for entry in entries:
            split = str(entry.get("provenance", {}).get("split", ""))
            if not split or "test" in split.lower():
                raise ValueError("threshold calibration must identify a disjoint validation split")
    strict = np.asarray(strict_thresholds, dtype=float)
    if strict.shape != (3,) or not np.isfinite(strict).all():
        raise ValueError("three finite strict thresholds required")
    target = records[target_action]
    lower = np.asarray(target["mean"]) - confidence_sigma * np.asarray(target["sem"])
    thresholds = strict.copy()
    thresholds[:2] = np.minimum(strict[:2], lower[:2] - np.asarray(quality_slack))
    upper_latency = max(v["mean"][2] + confidence_sigma * v["sem"][2] for v in records.values())
    thresholds[2] = max(strict[2], upper_latency + latency_slack_ms)
    thresholds[1] = max(0., thresholds[1])
    return dict(thresholds=thresholds.tolist(), strict_thresholds=strict.tolist(),
                label="calibrated_diagnostic", frozen_before_episode=True,
                exact_paper_reproduction=False, target_action=target_action,
                calibration_actions=actions, calibration_records={str(k): v for k, v in records.items()},
                confidence_sigma=float(confidence_sigma), provenance=provenance or {},
                rule="predeclared middle validation anchor LCB minus fixed slack; latency validation UCB plus slack",
                warning="A real expanding safe frontier is not guaranteed; no test measurements used.")


@dataclass
class SafeBOConfig:
    actions: tuple
    thresholds: tuple
    seed_actions: tuple = ()
    seed_repeats: int = 4
    confidence_sigma: float = 2.8
    seed_confidence_sigma: float = 3.2
    length_scale: float = .13
    output_scale: tuple = (5., .10, 2.)
    prior_mean: tuple | None = None
    observation_sem_floor: tuple = (.03, .003, .02)
    metric_lower_bounds: tuple = (-30., 0., 0.)
    metric_upper_bounds: tuple = (100., 1., 1e6)
    latency_scope: str = "transceiver_processing"
    latency_cost_weight: float = .002
    rate_denominator: float = 96.
    include_controller_latency: bool = False
    seed: int = 20261021
    max_violations: int = 2
    min_rounds: int = 10
    convergence_width: float = .01
    max_seed_actions: int = 2
    threshold_provenance: dict | None = None
    prior_provenance: dict | None = None

    def __post_init__(self):
        self.actions = tuple(float(a) for a in self.actions)
        self.thresholds = tuple(float(a) for a in self.thresholds)
        if len(self.actions) < 2 or tuple(sorted(set(self.actions))) != self.actions:
            raise ValueError("actions must be a sorted unique finite one-dimensional grid")
        if self.actions[0] <= 0:
            raise ValueError("communication actions must have positive rate")
        arrays = [self.actions, self.thresholds, self.output_scale,
                  self.observation_sem_floor, self.metric_lower_bounds, self.metric_upper_bounds]
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("all domain, threshold, scale and metric bounds must be finite")
        if any(len(a) != 3 for a in arrays[1:]):
            raise ValueError("metric parameters require three values")
        if not 0 <= self.thresholds[1] <= 1 or self.thresholds[2] <= 0:
            raise ValueError("invalid accuracy/latency threshold")
        if min(self.output_scale) <= 0 or min(self.observation_sem_floor) <= 0:
            raise ValueError("positive metric scales and observation SEM floors required")
        if np.any(np.asarray(self.metric_lower_bounds) >= np.asarray(self.metric_upper_bounds)):
            raise ValueError("metric lower bounds must be smaller than upper bounds")
        if not .001 <= self.length_scale <= 2. or self.confidence_sigma < 1.96:
            raise ValueError("invalid fixed GP length scale or confidence width")
        scalars = (self.length_scale, self.confidence_sigma, self.seed_confidence_sigma,
                   self.latency_cost_weight, self.rate_denominator, self.convergence_width)
        if not np.isfinite(scalars).all() or self.seed_confidence_sigma < 1.96:
            raise ValueError("all scalar parameters must be finite and seed confidence >= 1.96")
        if self.seed_repeats < 2 or self.max_violations < 1:
            raise ValueError("need repeated validation and at least one allowed violation")
        if self.rate_denominator <= 0 or self.latency_cost_weight < 0:
            raise ValueError("invalid cost definition")
        if self.min_rounds < 0 or self.convergence_width < 0:
            raise ValueError("round limit and convergence width must be nonnegative")
        if self.latency_scope not in ("transceiver_processing", "end_to_end"):
            raise ValueError("latency_scope must explicitly identify the constrained quantity")
        if self.include_controller_latency and self.latency_scope != "end_to_end":
            raise ValueError("controller time must not be added to processing-only latency")
        self.seed_actions = tuple(float(a) for a in (self.seed_actions or (self.actions[-1],)))
        if (len(self.seed_actions) > self.max_seed_actions or len(set(self.seed_actions)) != len(self.seed_actions)
                or any(a not in self.actions for a in self.seed_actions)):
            raise ValueError("only one or two predeclared seed actions may be validated")
        if self.prior_mean is None:
            self.prior_mean = (self.thresholds[0] - 3., max(0., self.thresholds[1] - .08), self.thresholds[2] + 1.)
        if len(self.prior_mean) != 3 or not np.isfinite(self.prior_mean).all():
            raise ValueError("prior mean must contain three finite metrics")
        if self.threshold_provenance is None:
            self.threshold_provenance = dict(source="user_predeclared", frozen_before_episode=True)
        if not self.threshold_provenance.get("frozen_before_episode", False):
            raise ValueError("threshold provenance must state frozen_before_episode=True")
        if self.prior_provenance is None:
            self.prior_provenance = dict(source="declared_pessimistic_prior", fitted_on_test=False)
        if self.prior_provenance.get("fitted_on_test", False):
            raise ValueError("test-fitted prior is forbidden")


class IndependentMetricGP:
    """Three standardized fixed-hyperparameter Matérn-5/2 GPs, heteroscedastic SEM."""

    def __init__(self, config):
        self.config = config
        self.grid = np.asarray(config.actions, dtype=float)
        self.x = (self.grid - self.grid[0]) / (self.grid[-1] - self.grid[0])
        self.scale = np.asarray(config.output_scale)
        self.offset = np.asarray(config.prior_mean)
        distance = np.abs(self.x[:, None] - self.x[None, :]) / config.length_scale
        z = math.sqrt(5.) * distance
        self.kernel = (1. + z + z ** 2 / 3.) * np.exp(-z)

    def posterior(self, observations):
        count = len(self.grid)
        mean = np.repeat(self.offset[None, :], count, axis=0)
        covariance = np.repeat(self.kernel[None, :, :], 3, axis=0)
        if observations:
            indices = np.asarray([self.config.actions.index(float(o["action"])) for o in observations])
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
        variances = np.maximum(np.stack([np.diag(v) for v in covariance], axis=1), 0.)
        return mean, variances, covariance


class SafeBOEpisode:
    """Checkpointable actual-measurement loop; unqueried outcomes are inaccessible."""

    def __init__(self, config, context, evaluator: Callable, output_dir):
        # Hold independent copies so outer study loops cannot mutate the frozen
        # thresholds/prior/context of an already-started episode accidentally.
        self.config = copy.deepcopy(config)
        config = self.config
        self.context = copy.deepcopy(context)
        for key in ("channel", "snr_db", "source_cohort", "latency_scope"):
            if key not in self.context:
                raise ValueError("fixed context requires " + key)
        if self.context["latency_scope"] != config.latency_scope:
            raise ValueError("context and constrained latency scopes differ")
        self.evaluator = evaluator
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / "episode_state.json"
        self.spec = dict(version=VERSION, config=asdict(config), context=self.context)
        self.fingerprint = hashlib.sha256(json.dumps(self.spec, sort_keys=True, default=_jsonable).encode()).hexdigest()
        self.gp = IndependentMetricGP(config)
        self.rng = np.random.default_rng(config.seed)
        self.state = dict(fingerprint=self.fingerprint, spec=self.spec, status="needs_seed",
                          observations=[], seed_attempts=[], seed_action=None, rows=[], snapshots=[],
                          violations=0, recovery_required=False, pending=None, rng=self.rng.bit_generator.state)
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved["fingerprint"] != self.fingerprint:
                raise ValueError("episode/context/settings changed; use a new episode directory")
            self.state = saved
            self.rng.bit_generator.state = saved["rng"]

    def save(self):
        self.state["rng"] = self.rng.bit_generator.state
        _atomic_json(self.path, self.state)

    def _measurement(self, value, decision_ms=0.):
        value = validate_measurement(value)
        scope = value["provenance"].get("latency_scope")
        if scope != self.config.latency_scope:
            raise ValueError("evaluator must report the configured latency_scope")
        if value["provenance"].get("source_cohort") != self.context["source_cohort"]:
            raise ValueError("seed/online measurements must use the declared fixed source_cohort")
        if value["provenance"].get("channel") != self.context["channel"]:
            raise ValueError("measurement channel differs from the fixed episode context")
        observed_snr = value["provenance"].get("snr_db")
        if observed_snr is None or not np.isfinite(float(observed_snr)) or abs(float(observed_snr) - float(self.context["snr_db"])) > 1e-8:
            raise ValueError("measurement snr_db differs from the fixed episode context")
        if self.config.include_controller_latency:
            value["mean"][2] += decision_ms / value["n"]
            value["provenance"]["controller_ms_amortized"] = decision_ms / value["n"]
        if ((np.asarray(value["mean"]) < self.config.metric_lower_bounds).any()
                or (np.asarray(value["mean"]) > self.config.metric_upper_bounds).any()):
            raise ValueError("actual measurement is outside declared finite metric bounds")
        return value

    def _bounds(self, mean, variances, sigma=None):
        sigma = self.config.confidence_sigma if sigma is None else sigma
        width = sigma * np.sqrt(np.maximum(variances, 0.))
        lower = np.clip(mean - width, self.config.metric_lower_bounds, self.config.metric_upper_bounds)
        upper = np.clip(mean + width, self.config.metric_lower_bounds, self.config.metric_upper_bounds)
        return lower, upper

    def _safe(self, lower, upper):
        thresholds = np.asarray(self.config.thresholds)
        return (lower[..., 0] >= thresholds[0]) & (lower[..., 1] >= thresholds[1]) & (upper[..., 2] <= thresholds[2])

    def _stop_requested(self, stop_callback, resume_status):
        if stop_callback is not None and bool(stop_callback()):
            self.state["status"] = "interrupted"
            self.state["resume_status"] = resume_status
            self.save()
            return True
        return False

    def certify_seed(self, validation_evaluator, stop_callback=None):
        """Only predeclared seed actions evaluated; failed seed trials remain audit data.

        Validation observations at the first certified seed alone initialize the
        online GP. No other sparse threshold/prior calibration anchors are fed in.
        """
        if self.state["status"] != "needs_seed":
            return self.state["seed_action"] is not None
        for action in self.config.seed_actions:
            attempts = [v for v in self.state["seed_attempts"] if v["action"] == action]
            for repeat in range(len(attempts), self.config.seed_repeats):
                if self._stop_requested(stop_callback, "needs_seed"):
                    return False
                seed = int(self.rng.integers(1, 2 ** 31 - 1))
                value = self._measurement(validation_evaluator(action, seed))
                split = str(value["provenance"].get("split", ""))
                if not split or "test" in split.lower():
                    raise ValueError("seed certification must use a named disjoint validation split")
                attempt = dict(action=action, repeat=repeat, seed=seed, measurement=value)
                self.state["seed_attempts"].append(attempt)
                attempts.append(attempt)
                self.save()
            aggregate = aggregate_measurements([v["measurement"] for v in attempts])
            lower, upper = self._bounds(np.asarray(aggregate["mean"]), np.asarray(aggregate["sem"]) ** 2,
                                        self.config.seed_confidence_sigma)
            if bool(self._safe(lower, upper)):
                self.state["seed_action"] = action
                self.state["seed_certificate"] = dict(action=action, measurement=aggregate,
                                                       lower=lower.tolist(), upper=upper.tolist(),
                                                       status="empirical_validation_confidence_only")
                self.state["observations"].append(dict(action=action, source="seed_validation", measurement=aggregate))
                self.state["status"] = "running"
                self.save()
                return True
        self.state["status"] = "seed_infeasible"
        self.save()
        return False

    def posterior_snapshot(self):
        mean, variance, covariance = self.gp.posterior(self.state["observations"])
        lower, upper = self._bounds(mean, variance)
        safe = self._safe(lower, upper)
        rate = np.asarray(self.config.actions) / self.config.rate_denominator
        cost_lower = rate + self.config.latency_cost_weight * lower[:, 2]
        cost_upper = rate + self.config.latency_cost_weight * upper[:, 2]
        minimizers = safe & (cost_lower <= np.min(cost_upper[safe]) + 1e-12) if safe.any() else safe.copy()
        expanders = np.zeros(len(safe), dtype=bool)
        possible_expansions = np.zeros(len(safe), dtype=int)
        # Closed-form rank-one optimistic GP conditioning. These values are
        # ephemeral and never appended to the actual observation list.
        for index in np.flatnonzero(safe):
            optimistic = np.array([upper[index, 0], upper[index, 1], lower[index, 2]])
            fantasy_mean = mean.copy()
            fantasy_variance = variance.copy()
            for metric in range(3):
                denominator = variance[index, metric] + self.config.observation_sem_floor[metric] ** 2
                coupling = covariance[metric, :, index]
                fantasy_mean[:, metric] += coupling / denominator * (optimistic[metric] - mean[index, metric])
                fantasy_variance[:, metric] -= coupling ** 2 / denominator
            fl, fu = self._bounds(fantasy_mean, np.maximum(fantasy_variance, 0.))
            possible_expansions[index] = int((self._safe(fl, fu) & ~safe).sum())
            expanders[index] = possible_expansions[index] > 0
        normalized_width = np.max((upper - lower) / self.config.output_scale, axis=1)
        return dict(round=len(self.state["rows"]), actions=list(self.config.actions),
                    mean=mean.tolist(), lower=lower.tolist(), upper=upper.tolist(),
                    observed_actions=[v['action'] for v in self.state['observations']],
                    observed_means=[v['measurement']['mean'] for v in self.state['observations']],
                    variance=variance.tolist(), safe=safe.tolist(), expanders=expanders.tolist(),
                    potential_minimizers=minimizers.tolist(), possible_expansions=possible_expansions.tolist(),
                    normalized_width=normalized_width.tolist(), cost_lower=cost_lower.tolist(), cost_upper=cost_upper.tolist(),
                    actual_observations=len(self.state["observations"]),
                    queried_actions=[v["action"] for v in self.state["observations"]],
                    algorithm="credible_bound_safeopt_variant_without_Lipschitz_theorem")

    def decide(self):
        snapshot = self.posterior_snapshot()
        safe = np.asarray(snapshot["safe"])
        if not safe.any():
            return None, "no_certified_safe_action", snapshot
        if self.state["recovery_required"]:
            seed_index = self.config.actions.index(self.state["seed_action"])
            if not safe[seed_index]:
                return None, "recovery_seed_no_longer_certified", snapshot
            return seed_index, "recover_at_validation_seed", snapshot
        expanders = np.asarray(snapshot["expanders"])
        minimizers = np.asarray(snapshot["potential_minimizers"])
        candidates = safe & (expanders | minimizers)
        widths = np.asarray(snapshot["normalized_width"])
        if (len(self.state["rows"]) >= self.config.min_rounds and not expanders.any()
                and widths[candidates].max(initial=0.) <= self.config.convergence_width):
            return None, "posterior_converged_no_expander", snapshot
        indices = np.flatnonzero(candidates)
        # Maximum normalized credible width is the primary SafeOpt criterion.
        # Cost breaks numerical ties, never unknown ground truth.
        index = max(indices, key=lambda j: (widths[j], -snapshot["cost_lower"][j]))
        reason = "safe_expander_max_uncertainty" if expanders[index] else "safe_potential_minimizer_max_uncertainty"
        return int(index), reason, snapshot

    def run(self, rounds, validation_evaluator=None, stop_callback=None):
        if self.state["status"] == "interrupted":
            self.state["status"] = self.state.pop("resume_status")
        if self.state["status"] == "round_budget_reached" and len(self.state["rows"]) < int(rounds):
            self.state["status"] = "running"
        if self.state["status"] == "needs_seed":
            if validation_evaluator is None:
                raise ValueError("a separate validation evaluator is required for seed certification")
            self.certify_seed(validation_evaluator, stop_callback=stop_callback)
        if self.state["status"] != "running":
            self.export()
            return self.summary()
        for _ in range(len(self.state["rows"]), int(rounds)):
            if self._stop_requested(stop_callback, "running"):
                break
            pending = self.state["pending"]
            if pending is None:
                tick = time.perf_counter()
                index, reason, snapshot = self.decide()
                elapsed = (time.perf_counter() - tick) * 1000.
                if index is None:
                    self.state["status"] = reason
                    self.state["snapshots"].append(snapshot)
                    self.save()
                    break
                pending = dict(index=index, action=self.config.actions[index], reason=reason,
                               seed=int(self.rng.integers(1, 2 ** 31 - 1)), decision_ms=elapsed, snapshot=snapshot)
                self.state["pending"] = pending
                self.save()
            value = self._measurement(self.evaluator(pending["action"], pending["seed"]), pending["decision_ms"])
            index = pending["index"]
            snapshot = pending["snapshot"]
            actual = np.asarray(value["mean"])
            bad = [bool(actual[0] < self.config.thresholds[0]), bool(actual[1] < self.config.thresholds[1]),
                   bool(actual[2] > self.config.thresholds[2])]
            self.state["observations"].append(dict(action=pending["action"], source="online_actual", measurement_seed=pending["seed"], measurement=value))
            after = self.posterior_snapshot()
            before_safe = np.asarray(snapshot["safe"])
            after_safe = np.asarray(after["safe"])
            row = dict(round=len(self.state["rows"]) + 1, action=pending["action"],
                       payload_rate=pending["action"] / self.config.rate_denominator,
                       psnr_db=actual[0], accuracy=actual[1], latency_ms=actual[2],
                       objective_cost=pending["action"] / self.config.rate_denominator + self.config.latency_cost_weight * actual[2],
                       decision_ms=pending["decision_ms"], measurement_seed=pending["seed"], reason=pending["reason"],
                       selected_gp_safe=bool(before_safe[index]), selected_expander=bool(snapshot["expanders"][index]),
                       safe_count_before=int(before_safe.sum()), safe_count_after=int(after_safe.sum()),
                       newly_safe_actions=np.asarray(self.config.actions)[after_safe & ~before_safe].tolist(),
                       removed_safe_actions=np.asarray(self.config.actions)[before_safe & ~after_safe].tolist(),
                       measured_violation=any(bad), psnr_violation=bad[0], accuracy_violation=bad[1], latency_violation=bad[2],
                       selected_normalized_width=snapshot["normalized_width"][index], measurement_n=value["n"])
            self.state["rows"].append(row)
            snapshot.update(selected_action=pending["action"], selected_index=index, reason=pending["reason"])
            self.state["snapshots"].append(snapshot)
            recovering = self.state["recovery_required"]
            if any(bad):
                self.state["violations"] += 1
                self.state["recovery_required"] = True
                if recovering or self.state["violations"] >= self.config.max_violations:
                    self.state["status"] = "aborted_measured_safety_violation"
            else:
                self.state["recovery_required"] = False
            self.state["pending"] = None
            self.save()
            if self.state["status"] != "running":
                break
        if self.state["status"] == "running" and len(self.state["rows"]) >= int(rounds):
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
        """A GP-safe recommendation, selected without any unseen audit outcomes."""
        if not self.state["observations"]:
            return None
        snap = self.posterior_snapshot()
        indices = np.flatnonzero(snap["safe"])
        if not len(indices):
            return None
        mean = np.asarray(snap["mean"])
        costs = np.asarray(self.config.actions) / self.config.rate_denominator + self.config.latency_cost_weight * mean[:, 2]
        return self.config.actions[int(indices[np.argmin(costs[indices])])]

    def summary(self):
        rows = self.state["rows"]
        return dict(status=self.state["status"], rounds=len(rows), seed_action=self.state["seed_action"],
                    recommended_action=self.recommend_action(),
                    seed_certified=self.state["seed_action"] is not None, measured_violations=self.state["violations"],
                    unique_online_actions=len({v["action"] for v in rows}),
                    initial_safe_count=rows[0]["safe_count_before"] if rows else 0,
                    final_safe_count=rows[-1]["safe_count_after"] if rows else 0,
                    total_added_safe_actions=sum(len(v["newly_safe_actions"]) for v in rows),
                    safe_set_is_forced_monotone=False, actual_measurements_only=True,
                    prior_full_grid_observations=0, exact_paper_reproduction=False,
                    threshold_provenance=self.config.threshold_provenance, context=self.context,
                    latency_scope=self.config.latency_scope,
                    objective="payload_rate + latency_cost_weight * chosen_latency_ms",
                    safety_claim="Empirical cohort mean GP credible bounds; no global or per-image safety guarantee.",
                    expansion_claim="Observed posterior expansion only; an empty frontier or seed infeasibility is retained.")

    def export(self):
        _atomic_json(self.output_dir / "summary.json", self.summary())
        _atomic_json(self.output_dir / "snapshots.json", self.state["snapshots"])
        if self.state["rows"]:
            with (self.output_dir / "queries.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.state["rows"][0]))
                writer.writeheader()
                writer.writerows(self.state["rows"])

    def render(self, animate=True, max_frames=50):
        """Measured-query plots and self-contained slider/play HTML animation."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.export()
        snapshots = self.state["snapshots"]
        channel=str(self.context.get('channel',''))
        first=self.state['seed_attempts'][0]['measurement']['provenance'] if self.state['seed_attempts'] else {}
        scope='ANALYTIC ONLY - NOT CIFAR' if 'ANALYTIC' in channel.upper() else ('SYNTHETIC CPU DEBUG' if first.get('profile')=='debug' else 'Frozen-transceiver measurement')
        if not snapshots:
            # A failed seed is a result, not an empty/illegible posterior chart.
            attempts=self.state['seed_attempts']
            fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
            if attempts:
                x=np.arange(1,len(attempts)+1)
                means=np.asarray([v['measurement']['mean'] for v in attempts])
                sem=np.asarray([v['measurement']['sem'] for v in attempts])
                for metric,axis in enumerate(axes):
                    axis.errorbar(x,means[:,metric],yerr=self.config.seed_confidence_sigma*sem[:,metric],fmt='o',capsize=3,label='Actual seed measurement with uncertainty')
            for metric,axis in enumerate(axes):
                axis.axhline(self.config.thresholds[metric],ls='--',color='tab:red',label='Frozen threshold')
                axis.set_ylabel(METRICS[metric]);axis.grid(alpha=.2);axis.legend(fontsize=8)
            axes[-1].set_xlabel('Seed certification repetition')
            fig.suptitle(scope+' | '+self.state['status']+'; no online exploration')
            fig.tight_layout();buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=120);plt.close(fig)
            path=self.output_dir/'seed_feasibility.png';path.write_bytes(buffer.getvalue())
            html=self.output_dir/'seed_infeasible.html'
            encoded=base64.b64encode(buffer.getvalue()).decode('ascii')
            html.write_text("<!doctype html><meta charset='utf-8'><title>Seed feasibility</title><h2>No certified seed: online exploration did not start</h2><p>These are actual seed measurements. No safe region was invented.</p><img style='max-width:100%' src='data:image/png;base64,"+encoded+"'>",encoding='utf-8')
            return [str(path),str(html)]
        chosen = np.unique(np.linspace(0, len(snapshots) - 1, min(max_frames, len(snapshots))).astype(int))
        frames = []
        figure_path = self.output_dir / "safe_bo_posterior.png"
        history_path = self.output_dir / "safe_bo_history.png"
        for position in chosen if animate else [chosen[-1]]:
            snap = snapshots[int(position)]
            x = np.asarray(snap["actions"]) / self.config.rate_denominator
            lower, upper, mean = (np.asarray(snap[k]) for k in ("lower", "upper", "mean"))
            safe, expanders = np.asarray(snap["safe"]), np.asarray(snap["expanders"])
            fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
            for metric, axis in enumerate(axes[:3]):
                axis.fill_between(x, lower[:, metric], upper[:, metric], color="tab:blue", alpha=.2, label="GP credible interval")
                axis.plot(x, mean[:, metric], color="tab:blue", label="GP posterior")
                axis.axhline(self.config.thresholds[metric], color="tab:red", ls="--", label="Frozen threshold")
                axis.scatter(x[safe], mean[safe, metric], color="tab:orange", s=20, label="Certified by GP bounds")
                axis.scatter(x[expanders], mean[expanders, metric], color="tab:green", marker="x", s=40, label="Potential expanders")
                observed_x=np.asarray(snap.get('observed_actions',[]))/self.config.rate_denominator
                observed_y=np.asarray(snap.get('observed_means',[]))
                if len(observed_x):axis.scatter(observed_x,observed_y[:,metric],s=14,color='black',label='Actual observations so far',zorder=5)
                if "selected_index" in snap:
                    j = snap["selected_index"]
                    axis.axvline(x[j], color="black", ls=":", label="Actual next query")
                axis.set_ylabel(METRICS[metric]); axis.grid(alpha=.2)
            axes[0].legend(fontsize=7, ncol=2)
            axes[0].set_title(f"{scope} | fixed-context Safe BO: round {snap['round'] + 1}")
            axes[3].step(x, safe.astype(int), where="mid", label="Safe set")
            axes[3].scatter(x[expanders], np.ones(expanders.sum()) * 1.1, marker="x", color="tab:green", label="Expanders")
            axes[3].set_ylim(-.1, 1.3); axes[3].set_ylabel("Admissibility"); axes[3].set_xlabel("Payload complex-symbol ratio")
            axes[3].legend(fontsize=8); axes[3].grid(alpha=.2)
            fig.tight_layout()
            buffer = io.BytesIO(); fig.savefig(buffer, format="png", dpi=110)
            if int(position) == chosen[-1]:
                figure_path.write_bytes(buffer.getvalue())
            if animate:
                frames.append("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"))
            plt.close(fig)
        rows = self.state["rows"]
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        if rows:
            rounds = [v["round"] for v in rows]
            axes[0].step(rounds, [v["safe_count_after"] for v in rows], where="post", label="Posterior safe-set size")
            axes[0].plot(rounds, [len({w["action"] for w in rows[:i + 1]}) for i in range(len(rows))], label="Unique actual queries")
            axes[1].plot(rounds, [v["payload_rate"] for v in rows], "o-", label="Actually queried rate")
            axes[2].plot(rounds, [v["selected_normalized_width"] for v in rows], label="Selected credible width")
            for v in rows:
                if v["measured_violation"]:
                    for axis in axes: axis.axvline(v["round"], color="tab:red", alpha=.4)
        for axis in axes: axis.legend(); axis.grid(alpha=.2)
        axes[0].set_ylabel("Count"); axes[1].set_ylabel("Payload ratio"); axes[2].set_ylabel("Normalized width"); axes[2].set_xlabel("Actual measurement round")
        fig.suptitle(scope+"\nActual queries and posterior expansion; red lines indicate measured violations",fontsize=12)
        fig.tight_layout(); fig.savefig(history_path, dpi=130); plt.close(fig)
        paths = [str(figure_path), str(history_path)]
        if animate:
            html_path = self.output_dir / "safe_bo_expansion.html"
            payload = json.dumps(frames)
            html_path.write_text("<!doctype html><meta charset='utf-8'><title>Measured Safe BO expansion</title>"
                "<style>body{font:16px sans-serif;max-width:1050px;margin:auto}img{width:100%}input{width:70%}</style>"
                "<h2>Measured Safe BO posterior</h2><p>GP credible-bound variant. No global safety guarantee. "
                "Safe sets may expand, contract or stall. Each frame precedes an actual query.</p>"
                "<button id='play'>Play / pause</button><input id='slider' type='range' min='0' value='0'><span id='label'></span><img id='frame'>"
                "<script>const frames=" + payload + ";const s=document.getElementById('slider');s.max=frames.length-1;"
                "function show(){document.getElementById('frame').src=frames[+s.value];document.getElementById('label').textContent=(+s.value+1)+' / '+frames.length;}"
                "s.oninput=show;let timer=null;document.getElementById('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;}"
                "else{timer=setInterval(()=>{s.value=(+s.value+1)%frames.length;show();},650);}};show();</script>", encoding="utf-8")
            paths.append(str(html_path))
        return paths
