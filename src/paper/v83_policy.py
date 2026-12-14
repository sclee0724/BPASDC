"""Prespecified causal ablations of exploration cost; safety bounds are unchanged.

Progress pauses are operational, not proofs of optimality. Utility is a heuristic
posterior variance reduction at potentially feasible lower-rate arms per excess
query cost. It does not change GP safety eligibility or observe future draws.
"""
import math
import numpy as np
from v82_policy import AdaptiveController, config, optimistic_improvements
from v80_policy import bounds


def cases(accuracy):
    matched = config('B_v82_matched', 'adaptive', query_budget=64 if accuracy == .75 else 24,
        stable_window=24 if accuracy == .75 else 16, review_interval=80 if accuracy == .75 else 60)
    original = config('A_periodic', 'periodic')
    common = dict(case_study_version=83, progress_patience=0, utility=False,
                  utility_cost_weight=.12, probe_draw_cap=3)
    variants = [original, matched,
        config('C_budget24', 'adaptive', query_budget=24, stable_window=16),
        config('D_novelty', 'adaptive', query_budget=64, stable_window=24,
               duplicate_limit=1, duplicate_cooldown=60, probe_draw_cap=2),
        config('E_utility', 'adaptive', query_budget=64, stable_window=24, utility=True),
        config('F_progress16', 'adaptive', query_budget=64, stable_window=16, progress_patience=16),
        config('G_combined16', 'adaptive', query_budget=64, stable_window=16, progress_patience=16,
               utility=True, duplicate_limit=1, duplicate_cooldown=60, probe_draw_cap=2),
        config('H_combined24', 'adaptive', query_budget=64, stable_window=24, progress_patience=24,
               review_interval=80, utility=True, duplicate_limit=1, duplicate_cooldown=60, probe_draw_cap=2)]
    return [dict(common, **v) for v in variants]


def lower_rate_utility(snap, thresholds, cost_weight=.12):
    """Variance-reduction heuristic, evaluated only on already available posterior."""
    n=len(snap['keys']);inc=snap['incumbent']
    possible=optimistic_improvements(snap,thresholds)
    if inc is None or not possible.any():return np.zeros(n)
    ids=np.flatnonzero(possible)
    p,a,d=thresholds
    margins=np.c_[snap['lower'][:,0]-p,snap['lower'][:,1]-a,d-snap['upper'][:,2]]
    binding=np.argmin(margins / np.array([.5,.02,.3]),axis=1)
    pop=np.asarray(snap['population_floor'])
    benefit=np.zeros(n)
    for j in ids:
        m=binding[j]
        denominator=np.maximum(1e-12,snap['var'][:,m]+pop[m]**2)
        reduction=snap['cov'][m,j,:]**2/denominator
        fraction=np.minimum(1.,reduction/max(snap['var'][j,m],pop[m]**2,1e-12))
        benefit += (snap['rates'][inc]-snap['rates'][j])*fraction
    surcharge=1+cost_weight*np.maximum(0.,(snap['rates']-snap['rates'][inc])*96)
    return benefit/surcharge


class CaseController(AdaptiveController):
    def _epoch(self,t):
        super()._epoch(t)
        self.best_direct_rate=math.inf
        self.last_rate_improvement=t
        self.progress_pause=False
        self._now=t
        self.last_utility=0.

    def _choose(self,snap,t):
        c=self.exploration
        if not c.get('utility') and c.get('probe_draw_cap',3)==3:
            return super()._choose(snap,t)
        counts=np.array([self.store.groups.get(k,{}).get('count',0) for k in snap['keys']])
        cap=min(self.capacity,c.get('probe_draw_cap',3))
        active=snap['safe']&(snap['expanders']|snap['minimizers'])&(counts<cap)
        available=active & np.array([t>=self.blocked_until.get(k,-1) for k in snap['keys']])
        ix=np.flatnonzero(available)
        if not len(ix):return snap['incumbent'],'exploit_no_available_information',int(active.sum())
        score=lower_rate_utility(snap,self.thresholds,c.get('utility_cost_weight',.12)) if c.get('utility') else snap['score']
        index=int(max(ix,key=lambda i:(score[i]/math.sqrt(1+counts[i])/(1+self.duplicates[snap['keys'][i]]),
                                       snap['gain'][i],-snap['rates'][i])))
        self.last_utility=float(score[index])
        return index,('safe_expander' if snap['expanders'][index] else 'safe_minimizer'),int(active.sum()-available.sum())

    def decide(self,t):
        self._now=t
        self.last_utility=0.
        # Do not apply an old epoch's plateau to a pending channel reset.
        if not self.pending and self.exploration.get('progress_patience',0):
            snap=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=True)
            patience=self.exploration['progress_patience']
            if (self.state=='SEARCH' and self._ready(snap,t) and math.isfinite(self.best_direct_rate)
                    and t-self.last_rate_improvement>=patience):
                self._transition('EVIDENCE_PAUSE',t,'no_direct_safe_rate_improvement_operational_pause')
                self.progress_pause=True
        key,reason,snap=super().decide(t)
        self.decision_meta.update(no_rate_improvement_rounds=max(0,t-self.last_rate_improvement),
            best_direct_rate_seen=None if not math.isfinite(self.best_direct_rate) else self.best_direct_rate,
            progress_pause_active=self.progress_pause and self.state=='EVIDENCE_PAUSE',
            chosen_utility_heuristic=self.last_utility,
            utility_scope='posterior heuristic; no future draw or grid reference')
        return key,reason,snap

    def observe(self,sample,t,declared_change=False):
        result=super().observe(sample,t,declared_change)
        if not self.exploration.get('progress_patience',0):return result
        _,bad,_,_,after=result
        # A real decrease in the directly GP-safe incumbent restarts progress.
        inc=after['incumbent']
        if inc is not None and after['gp_safe'][inc]:
            rate=float(after['rates'][inc])
            if rate<self.best_direct_rate-1e-12:
                self.best_direct_rate=rate;self.last_rate_improvement=t+1
                self.progress_pause=False
                if self.state=='EVIDENCE_PAUSE':self._transition('SEARCH',t,'new_lower_rate_requires_stability_check')
        if any(bad):self.progress_pause=False
        return result
