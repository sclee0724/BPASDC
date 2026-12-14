"""Empirical SafeOpt on expected QoS, with an explicit finite-batch mode.

No distribution-free safety theorem is claimed. Shared-image observation noise
is retained; repeated channel draws never increase the unique-image count.
"""
import math
from statistics import NormalDist
import numpy as np
from correlated_gp import CorrelatedTrendGP, aggregate_observations


class CorrectedGP(CorrelatedTrendGP):
    def __init__(self, config, calibration):
        super().__init__(calibration['prior']['keys'], config['actions'],
            calibration['prior'], calibration['length_scale'], config['sem_floor'])
        x = np.array([a['c']/48 for a in config['actions']])
        z = math.sqrt(5)*abs(x[:, None]-x[None, :])/calibration['length_scale']
        kernel = (1+z+z*z/3)*np.exp(-z)
        same = np.array([[a['mode']==b['mode'] for b in config['actions']]
                         for a in config['actions']])
        residual = np.asarray(calibration['discrepancy_std'])
        if residual.shape != (len(x), 3) or not np.isfinite(residual).all() or (residual < 0).any():
            raise ValueError('Invalid residual calibration')
        for m in range(3):
            self.covariance[m] += kernel*same*np.outer(residual[:, m], residual[:, m])


def intervals(mean, variance, beta):
    half = beta*np.sqrt(np.maximum(variance, 0))
    return mean-half, mean+half


def feasible(lower, upper, thresholds):
    p, a, t = thresholds
    return (lower[...,0] >= p) & (lower[...,1] >= a) & (upper[...,2] <= t)


def batch_variance(mean, panel_n):
    # Conservative Bernoulli variance even for channel-averaged correctness.
    # The PSNR and timing terms are explicitly approximate predictive margins.
    p = np.clip(mean[...,1], 0, 1)
    return np.stack([np.full_like(p, 4./panel_n),
        np.maximum(p*(1-p), 1e-6)/panel_n, np.full_like(p, .02**2)], axis=-1)


def measured_seed_bounds(config, calibration, observations):
    records = aggregate_observations([o for o in observations if o['source']=='seed'])
    certificates = {}
    for r in records:
        variance = np.maximum(r['sem'], calibration['population_floor'])**2
        if config['safety_target'] == 'batch':
            variance += batch_variance(r['mean'], config['panel_n'])
        lo, hi = intervals(r['mean'], variance, config['beta'])
        certificates[r['action']] = dict(passed=bool(feasible(lo,hi,config['thresholds'])),
            lower=lo.tolist(), upper=hi.tolist(), unique_images=r['n'],
            source='actual seed measurements; finite-image empirical bounds')
    return certificates


def snapshot(config, calibration, observations, round_index=0):
    gp = CorrectedGP(config, calibration)
    mean, latent_variance, covariance = gp.posterior(observations)
    # This is a lower bound on remaining population-mean uncertainty, not an
    # additional independent copy of the GP's sampling variance.
    floor = np.asarray(calibration['population_floor'])
    variance = np.maximum(latent_variance, floor**2)
    ml, mu = intervals(mean, variance, config['beta'])
    pv = variance + batch_variance(mean, config['panel_n'])
    pl, pu = intervals(mean, pv, config['beta'])
    lower, upper = (ml, mu) if config['safety_target']=='mean' else (pl, pu)
    gp_safe = feasible(lower, upper, config['thresholds'])
    certs = measured_seed_bounds(config, calibration, observations)
    keys = gp.keys
    seed_safe = np.array([certs.get(k, {}).get('passed', False) for k in keys])
    safe = gp_safe | seed_safe
    cost_lo = np.array([a['c']/96 for a in config['actions']]) + config['latency_weight']*lower[:,2]
    cost_hi = np.array([a['c']/96 for a in config['actions']]) + config['latency_weight']*upper[:,2]
    minimizers = safe & (cost_lo <= min(cost_hi[safe])+1e-12) if safe.any() else safe.copy()
    expanders = np.zeros(len(keys), bool)
    expansion_count = np.zeros(len(keys), int)
    for i in np.flatnonzero(safe):
        fantasy_mean = mean.copy()
        fantasy_var = latent_variance.copy()
        for m, direction in enumerate((1., 1., -1.)):
            # Optimistic single-observation update is an acquisition heuristic;
            # it never replaces an actual observation or certifies a new action.
            den = latent_variance[i,m]+max(config['sem_floor'][m],floor[m])**2
            cross = covariance[m,:,i]
            fantasy_mean[:,m] += cross/den * direction*config['beta']*math.sqrt(latent_variance[i,m])
            fantasy_var[:,m] -= cross**2/den
        fv = np.maximum(fantasy_var, floor**2)
        if config['safety_target']=='batch':
            fv += batch_variance(fantasy_mean, config['panel_n'])
        lo, hi = intervals(fantasy_mean, fv, config['beta'])
        expansion_count[i] = int((feasible(lo,hi,config['thresholds']) & ~safe).sum())
        expanders[i] = expansion_count[i] > 0
    return dict(round=round_index, keys=keys, actions=config['actions'],
        mean=mean.tolist(), variance=variance.tolist(), latent_variance=latent_variance.tolist(),
        lower=lower.tolist(), upper=upper.tolist(), mean_lower=ml.tolist(), mean_upper=mu.tolist(),
        next_batch_lower=pl.tolist(), next_batch_upper=pu.tolist(),
        gp_safe=gp_safe.tolist(), measured_seed_safe=seed_safe.tolist(), safe=safe.tolist(),
        seed_certificates=certs, minimizers=minimizers.tolist(), expanders=expanders.tolist(),
        possible_expansions=expansion_count.tolist(), cost_lower=cost_lo.tolist(), cost_upper=cost_hi.tolist(),
        uncertainty_width=np.max((upper-lower)/np.array([1.,.02,.3]),axis=1).tolist(),
        safety_target=config['safety_target'],
        guarantee='empirical GP credible bounds; no distribution-free operational safety guarantee')


def select(config, snap, rows):
    counts = np.array([sum(r['action']==k for r in rows) for k in snap['keys']])
    mask = np.array(snap['safe']) & (np.array(snap['minimizers']) | np.array(snap['expanders']))
    eligible = np.flatnonzero(mask & (counts < config['max_queries']))
    if not len(eligible):
        return None
    return int(max(eligible, key=lambda i:(snap['uncertainty_width'][i]/math.sqrt(1+counts[i]),
        snap['possible_expansions'][i], -snap['cost_lower'][i])))


def certificate_ranking(config, snap, images, sigma):
    pth, ath, tth = config['thresholds']
    rows = []
    for i, (key, arm) in enumerate(zip(snap['keys'], config['actions'])):
        mean = np.asarray(snap['mean'][i])
        var = np.asarray(snap['variance'][i])
        p = float(np.clip(mean[1], 1e-6, 1-1e-6))
        se = math.sqrt(p*(1-p)/images)
        expected_lcb = p-sigma*se
        probability = NormalDist().cdf((expected_lcb-ath)/math.sqrt(var[1]+se**2))
        safe = snap['safe'][i]
        rows.append(dict(action=key, c=arm['c'], mode=arm['mode'], gp_or_seed_safe=bool(safe),
            predicted_certificate_accuracy_lower=expected_lcb,
            predicted_pass_probability=probability,
            eligible=bool(safe and probability>=config['recommend_probability']
                and mean[0]-sigma*math.sqrt(var[0]+4/images)>=pth
                and mean[2]+sigma*math.sqrt(var[2]+.02**2)<=tth),
            objective=arm['c']/96+config['latency_weight']*mean[2]))
    return sorted(rows, key=lambda r:(not r['eligible'],r['objective']))


def empirical_certificate(measurement, thresholds, sigma):
    mean = np.asarray(measurement['mean'])
    sem = np.asarray(measurement['sem']).copy()
    n = measurement['n']
    sem[1] = max(sem[1], math.sqrt(max(1e-6,mean[1]*(1-mean[1]))/n), .5/n)
    lo, hi = intervals(mean, sem**2, sigma)
    return dict(passed=bool(feasible(lo,hi,thresholds)), lower=lo.tolist(), upper=hi.tolist(),
        unique_images=n, sigma=sigma,
        method='normal approximation with unique-image Bernoulli SEM floor; not an exact finite-sample bound')


def violation_flags(config, measurement, observations, action):
    p, a, t = config['thresholds']
    value = np.asarray(measurement['mean'])
    raw = [bool(value[0]<p), bool(value[1]<a), bool(value[2]>t)]
    aggregated = aggregate_observations([o for o in observations if o['action']==action])[0]
    lo, hi = intervals(aggregated['mean'], aggregated['sem']**2, config['beta'])
    # In mean mode a single noisy estimate below threshold is logged but is not
    # silently relabeled a latent-mean violation. Strong contrary evidence stops.
    confirmed = [bool(hi[0]<p), bool(hi[1]<a), bool(lo[2]>t)]
    stop = any(raw) if config['safety_target']=='batch' else any(confirmed)
    return raw, confirmed, stop

