"""Image-aware empirical Safe BO. No claim of distribution-free SafeOpt safety."""
import copy
import math
import numpy as np
from v6_control import JointMetricGP, JointSafeBOEpisode


def combine_images(measurements):
    """Repeated channel draws of one image are not new independent images."""
    groups = {}
    for record in measurements:
        image = record['image_statistics']
        ids, psnr, accuracy = image['ids'], image['psnr'], image['accuracy']
        if not len(ids) == len(psnr) == len(accuracy) or len(ids) != len(set(ids)):
            raise ValueError('Unique, aligned image statistics required')
        for key, p, a in zip(ids, psnr, accuracy):
            if not np.isfinite([p, a]).all() or not 0 <= a <= 1:
                raise ValueError('Invalid per-image observation')
            total = groups.setdefault(str(key), [0., 0., 0])
            total[0] += float(p)
            total[1] += float(a)
            total[2] += 1
    if len(groups) < 2:
        raise ValueError('At least two distinct images are required')
    values = np.array([[p/n, a/n] for p, a, n in groups.values()])
    means = values.mean(0)
    errors = values.std(0, ddof=1)/math.sqrt(len(values))
    # Wilson-inspired floor remains nonzero for all-correct/all-incorrect panels.
    errors[1] = max(errors[1], .5/len(values))
    latency = np.asarray([r['mean'][2] for r in measurements])
    latency_error = max(float(np.mean([r['sem'][2] for r in measurements]))/math.sqrt(len(measurements)),
                        float(latency.std(ddof=1)/math.sqrt(len(latency))) if len(latency)>1 else 0.)
    return dict(mean=[float(means[0]), float(means[1]), float(latency.mean())],
                sem=[float(errors[0]), float(errors[1]), max(.01, latency_error)], n=len(values),
                provenance=dict(unique_images=len(values), channel_panels=len(measurements),
                                repeated_images_are_independent=False))


class ImageAwareGP(JointMetricGP):
    def posterior(self, observations):
        by_action = {}
        for item in observations:
            by_action.setdefault(item['action'], []).append(item['measurement'])
        aggregated = [dict(action=key, measurement=combine_images(value)) for key, value in by_action.items()]
        self.last_aggregated = aggregated
        return super().posterior(aggregated)


class ImageAwareEpisode(JointSafeBOEpisode):
    def __init__(self, config, context, evaluator, output_dir, population_floor=(.05, .01, .02), max_queries=6):
        context = copy.deepcopy(context)
        context['v7_statistics'] = dict(population_floor=list(population_floor), max_queries=max_queries,
            repeated_images='aggregate by unique id', uncertainty='max of GP variance and sampling floor')
        super().__init__(config, context, evaluator, output_dir)
        self.gp = ImageAwareGP(self.config)
        self.population_floor = np.asarray(population_floor, dtype=float)
        self.max_queries = max_queries

    def _measurement(self, value, decision_ms=0.):
        result = super()._measurement(value, decision_ms)
        combine_images([result])
        return result

    def certify_seed(self, validation_evaluator, stop_callback=None):
        if self.state['status'] != 'needs_seed':
            return self.state['seed_action'] is not None
        for key in self.config.seed_actions:
            attempts = [v for v in self.state['seed_attempts'] if v['action'] == key]
            for repeat in range(len(attempts), self.config.seed_repeats):
                if self._stop(stop_callback, 'needs_seed'):
                    return False
                pending = self.state['seed_pending']
                if pending is None:
                    pending = dict(action=key, repeat=repeat, seed=int(self.rng.integers(1, 2**31-1)))
                    self.state['seed_pending'] = pending
                    self.save()
                if pending['action'] != key or pending['repeat'] != repeat:
                    raise ValueError('Pending seed state mismatch')
                measurement = self._measurement(validation_evaluator(key, pending['seed']))
                entry = dict(**pending, measurement=measurement)
                attempts.append(entry)
                self.state['seed_attempts'].append(entry)
                self.state['seed_pending'] = None
                self.save()
            aggregate = combine_images([r['measurement'] for r in attempts])
            sem = np.maximum(aggregate['sem'], self.population_floor)
            lower, upper = self._bounds(np.asarray(aggregate['mean']), sem**2, self.config.seed_confidence_sigma)
            if bool(self._safe(lower, upper)):
                self.state.update(seed_action=key, status='running')
                self.state['seed_certificate'] = dict(action=key, measurement=aggregate,
                    lower=lower.tolist(), upper=upper.tolist(), claim='empirical unique-image seed certificate')
                self.state['observations'].extend(dict(action=key, source='seed_validation',
                    measurement_seed=r['seed'], measurement=r['measurement']) for r in attempts)
                self.save()
                return True
        self.state['status'] = 'seed_infeasible'
        self.save()
        return False

    def posterior_snapshot(self):
        mean, variance, covariance = self.gp.posterior(self.state['observations'])
        total_variance = np.maximum(variance, self.population_floor[None, :]**2)
        lower, upper = self._bounds(mean, total_variance)
        safe = self._safe(lower, upper)
        rates = np.asarray([a.c/self.config.rate_denominator for a in self.config.actions])
        cost_lower = rates + self.config.latency_cost_weight*lower[:, 2]
        cost_upper = rates + self.config.latency_cost_weight*upper[:, 2]
        minimizers = safe & (cost_lower <= cost_upper[safe].min()+1e-12) if safe.any() else safe.copy()
        expanders = np.zeros(len(safe), dtype=bool)
        possible = np.zeros(len(safe), dtype=int)
        for index in np.flatnonzero(safe):
            # Fantasies can reduce GP uncertainty, never the image-sampling floor.
            delta = self.config.confidence_sigma*np.sqrt(variance[index])*np.array([1., 1., -1.])
            fm, fv = mean.copy(), variance.copy()
            for metric in range(3):
                den = variance[index, metric] + max(self.config.observation_sem_floor[metric],
                                                     self.population_floor[metric])**2
                coupling = covariance[metric, :, index]
                fm[:, metric] += coupling/den*delta[metric]
                fv[:, metric] -= coupling**2/den
            fl, fu = self._bounds(fm, np.maximum(fv, self.population_floor[None, :]**2))
            possible[index] = int((self._safe(fl, fu) & ~safe).sum())
            expanders[index] = possible[index] > 0
        width = np.max(2*self.config.confidence_sigma*np.sqrt(variance)/self.config.output_scale, axis=1)
        return dict(round=len(self.state['rows']), actions=[dict(c=a.c, mode=a.mode, depth=a.depth, key=a.key)
                    for a in self.config.actions], keys=list(self.config.keys), mean=mean.tolist(),
                    variance=total_variance.tolist(), gp_variance=variance.tolist(), lower=lower.tolist(), upper=upper.tolist(),
                    safe=safe.tolist(), expanders=expanders.tolist(), potential_minimizers=minimizers.tolist(),
                    possible_expansions=possible.tolist(), normalized_width=width.tolist(), cost_lower=cost_lower.tolist(),
                    cost_upper=cost_upper.tolist(), queried_actions=[r['action'] for r in self.state['observations']],
                    actual_observations=len(self.state['observations']),
                    algorithm='image-aware empirical credible-bound SafeOpt', population_floor=self.population_floor.tolist())

    def decide(self):
        snap = self.posterior_snapshot()
        safe = np.asarray(snap['safe'])
        if not safe.any():
            return None, 'no_gp_certified_safe_action', snap
        if self.state['recovery_required']:
            index = self.config.keys.index(self.state['seed_action'])
            return (index, 'recover_at_verified_seed', snap) if safe[index] else (None, 'recovery_seed_uncertified', snap)
        counts = np.array([sum(r['action'] == key for r in self.state['rows']) for key in self.config.keys])
        candidate = safe & (np.asarray(snap['expanders']) | np.asarray(snap['potential_minimizers']))
        candidate &= counts < self.max_queries
        if not candidate.any():
            return None, 'no_informative_certified_query', snap
        indices = np.flatnonzero(candidate)
        index = max(indices, key=lambda j: (snap['normalized_width'][j]/math.sqrt(1+counts[j]),
                                            snap['possible_expansions'][j], -snap['cost_lower'][j]))
        recent = self.state['rows'][-8:]
        if len(recent) == 8 and not any(snap['expanders']) and len({r['action'] for r in recent}) == 1:
            return None, 'stalled_at_sampling_uncertainty_floor', snap
        return int(index), ('safe_expander_image_aware' if snap['expanders'][index]
                             else 'safe_minimizer_image_aware'), snap

    def summary(self):
        result = super().summary()
        result.update(safety_claim='Empirical image-population credible bounds; no per-image or global guarantee.',
            repeated_image_uncertainty='unique-image aggregation; no sample-size inflation from channel repeats',
            population_uncertainty_floor=self.population_floor.tolist(),
            search_domain='payload c within one declared receiver depth mode')
        if self.state['observations']:
            snap = self.posterior_snapshot()
            result['effective_unique_images_by_action'] = {r['action']: r['measurement']['n']
                                                           for r in self.gp.last_aggregated}
            certified = [a.c for i, a in enumerate(self.config.actions) if snap['safe'][i]]
            frontier = min(certified) if certified else 49
            candidates = [(i, a) for i, a in enumerate(self.config.actions) if a.c < frontier]
            if candidates:
                i, action = max(candidates, key=lambda item: item[1].c)
                low, high = snap['lower'][i], snap['upper'][i]
                result['nearest_lower_rate_candidate'] = dict(action=action.key, lower=low, upper=high,
                    blocking_constraints=[name for name, bad in [('psnr', low[0]<self.config.thresholds[0]),
                        ('accuracy', low[1]<self.config.thresholds[1]), ('latency', high[2]>self.config.thresholds[2])] if bad])
        return result


def independent_certificate(measurement, thresholds, sigma=3.2):
    means, errors = np.asarray(measurement['mean']), np.asarray(measurement['sem'])
    lower, upper = means-sigma*errors, means+sigma*errors
    passed = bool(lower[0] >= thresholds[0] and lower[1] >= thresholds[1] and upper[2] <= thresholds[2])
    return dict(passed=passed, mean=means.tolist(), sem=errors.tolist(), lower=lower.tolist(), upper=upper.tolist(),
                sigma=sigma, claim='Empirical independent validation certificate; not a distribution-free guarantee')
