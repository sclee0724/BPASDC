"""Event-driven Safe BO. No elapsed-time restart; safety GP remains unchanged.

Information scores are heuristics, not expected improvement or optimality proofs.
Only past queried measurements, fixed settings and received pilots enter policy.
"""
import collections
import math
import numpy as np
from lab_gp import GP, Store
from v80_common import gp_profile
from v80_policy import Controller, bounds
from v82_policy import optimistic_improvements
from v83_policy import CaseController, cases as old_cases


def cases(accuracy, min_information=.05, radius_c=6):
    old=old_cases(accuracy)
    a=dict(next(c for c in old if c['name']=='A_periodic'))
    b=dict(next(c for c in old if c['name']=='G_combined16'),name='B_v83_combined16')
    common=dict(b,case_study_version=84,query_budget=64,probe_draw_cap=3,
        min_information=float(min_information),radius_c=int(radius_c),
        max_attempts_per_arm=6,bad_confirmations=2,initial_mode_queries=4)
    return [a,b,dict(common,name='C_event_only',value_gate=False,local_first=False),
        dict(common,name='D_event_value',value_gate=True,local_first=False),
        dict(common,name='E_event_local',value_gate=True,local_first=True)]


def information_scores(snap, thresholds, cost_weight=.12):
    """Best lower-R target's reducible confidence variance, weighted in c units.

    A population uncertainty floor cannot be removed by repeatedly querying the
    same cohort. Subtract only variance reduction ABOVE that floor. Max rather
    than sum avoids rewarding a large pool of barely plausible target arms.
    """
    scores=np.zeros(len(snap['keys']))
    inc=snap['incumbent']
    if inc is None:return scores
    target=np.flatnonzero(optimistic_improvements(snap,thresholds))
    p,a,d=thresholds
    margins=np.c_[snap['lower'][:,0]-p,snap['lower'][:,1]-a,d-snap['upper'][:,2]]
    binding=np.argmin(margins/np.array([.5,.02,.3]),axis=1)
    floor=np.asarray(snap['population_floor'])**2
    for j in target:
        m=binding[j];before=max(float(snap['var'][j,m]),floor[m])
        reduction=snap['cov'][m,j,:]**2/np.maximum(1e-12,snap['var'][:,m]+floor[m])
        after=np.maximum(snap['var'][j,m]-reduction,floor[m])
        fraction=np.clip((before-after)/max(before,1e-12),0.,1.)
        gain_c=96*(snap['rates'][inc]-snap['rates'][j])
        scores=np.maximum(scores,gain_c*fraction)
    return scores/(1+cost_weight*np.maximum(0.,96*(snap['rates']-snap['rates'][inc])))


class EventController(CaseController):
    def _epoch(self,t):
        super()._epoch(t)
        self.arm_attempts=collections.Counter()
        self.duplicate_version={}
        self.bad_tokens=set();self.bad_streak=0
        self.held_key=None;self.search_generation=getattr(self,'search_generation',-1)+1
        self.last_information=0.;self.block_reason='';self.local_fallback=False
        self.resume_events=getattr(self,'resume_events',[])

    def _hold(self,t,reason):
        self._transition('EVIDENCE_PAUSE',t,reason)

    def _metadata(self,snap,reason,blocked=0):
        meta=super()._metadata(snap,reason,blocked)
        meta.update(event_driven=True,periodic_review_enabled=False,
            information_score=self.last_information,information_threshold=self.exploration['min_information'],
            information_gate_reason=self.block_reason,local_to_global_fallback=self.local_fallback,
            search_generation=self.search_generation,
            operational_stop_not_optimality=self.state=='EVIDENCE_PAUSE',
            monitoring='received CQI + current-action QoS; no separate large-R periodic probe')
        return meta

    def _pick(self,snap):
        counts=np.array([self.store.groups.get(k,{}).get('count',0) for k in snap['keys']])
        cap=min(self.capacity,self.exploration['probe_draw_cap'])
        eligible=snap['safe']&(snap['expanders']|snap['minimizers'])&(counts<cap)
        eligible &= np.array([self.arm_attempts[k]<self.exploration['max_attempts_per_arm'] and
            self.duplicate_version.get(k,-1)!=self.store.version for k in snap['keys']])
        ids=np.flatnonzero(eligible)
        if not len(ids):return None,'no_available_unique_information'
        if self.exploration['value_gate']:
            scores=information_scores(snap,self.thresholds,self.exploration['utility_cost_weight'])
            ids=ids[scores[ids]>=self.exploration['min_information']]
            if not len(ids):return None,'marginal_information_below_cost_gate'
        else:
            from v83_policy import lower_rate_utility
            scores=lower_rate_utility(snap,self.thresholds,self.exploration['utility_cost_weight'])
        # One initial coverage pass prevents committing to the first decoder
        # mode that happens to look informative under a cold, independent-mode
        # GP. This never repeats on a clock; only a real reset starts a new pass.
        modes={snap['keys'][i].split('_',1)[1] for i in ids}
        used={m:sum(v for k,v in self.arm_attempts.items() if k.endswith('_'+m)) for m in modes}
        if used and min(used.values())<self.exploration['initial_mode_queries']:
            least=min(used.values());ids=np.array([i for i in ids if used[snap['keys'][i].split('_',1)[1]]==least])
        if self.exploration['local_first']:
            radius=self.exploration['radius_c']/96
            near=ids[np.abs(snap['rates'][ids]-snap['rates'][snap['incumbent']])<=radius+1e-12]
            if len(near):ids=near
            else:self.local_fallback=True  # Global expansion allowed only through information gate.
        ix=int(max(ids,key=lambda i:(scores[i]/math.sqrt(1+counts[i]),snap['gain'][i],-snap['rates'][i])))
        self.last_information=float(scores[ix])
        return ix,'safe_expander' if snap['expanders'][ix] else 'safe_minimizer'

    def decide(self,t):
        self.last_reset_applied=False;self.last_information=0.;self.block_reason='';self.local_fallback=False
        if self.pending:
            self.gp=GP(self.actions,self.prior,gp_profile(self.candidate));self.store=Store()
            self.pending=False;self.last_reset=t;self.reanchor=3;self.watchdog=0
            self.resets.append(t+1);self.last_reset_applied=True
            old=self.state;self._epoch(t)
            self.transitions.append(dict(round=t+1,old=old,new='SEARCH',reason='causal_reset_after_feedback'))
            self.resume_events.append(dict(round=t+1,reason='channel_change_reset',cleared_gp=True))
        snap=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=True)
        inc=snap['incumbent']
        if inc is None:raise RuntimeError('No safe candidate including prequalified guard')
        if self.state=='EVIDENCE_PAUSE' and self.held_key is not None:
            if not snap['safe'][snap['keys'].index(self.held_key)]:
                self._transition('SEARCH',t,'held_action_lost_safety_certificate')
                self.resume_events.append(dict(round=t+1,reason='held_action_lost_safety_certificate',cleared_gp=False))
        possible=optimistic_improvements(snap,self.thresholds)
        self.gate_ready=self._ready(snap,t)
        if self.state=='SEARCH' and self.gate_ready:
            plateau=t-self.last_rate_improvement>=self.exploration['progress_patience']
            if not possible.any():self._transition('GP_RESOLVED',t,'no_optimistically_feasible_better_rate')
            elif plateau or self.exploration_attempts>=self.exploration['query_budget']:
                self._hold(t,'stable_no_progress_stop_without_timed_review')
        if self.state=='GP_RESOLVED' and possible.any():self._hold(t,'new_uncertainty_requires_evidence_not_timer')
        if self.reanchor:
            key=self.guard['key'];reason='three_round_reanchor';self.reanchor-=1
        elif self.watchdog:
            key=self.guard['key'];reason='violation_watchdog';self.watchdog-=1
        elif self.state in ('EVIDENCE_PAUSE','GP_RESOLVED'):
            key=snap['keys'][inc];reason='exploit_event_hold' if self.state=='EVIDENCE_PAUSE' else 'exploit_gp_resolved'
        else:
            ix,reason=self._pick(snap)
            if ix is None:
                self.block_reason=reason;self._hold(t,reason);ix=inc;reason='exploit_event_hold'
            key=snap['keys'][ix]
        if self.state=='EVIDENCE_PAUSE':self.held_key=snap['keys'][inc]
        if reason in ('safe_expander','safe_minimizer'):
            self.exploration_attempts+=1;self.arm_attempts[key]+=1
        self.last_reason=reason;self.decision_meta=self._metadata(snap,reason)
        return key,reason,snap

    def observe(self,sample,t,declared_change=False):
        # Same empirical GP update, detector, measured safety watchdog and
        # reset semantics as V83. No true channel identity enters this method.
        mean,bad,event,fresh,after=Controller.observe(self,sample,t,declared_change)
        inc=after['incumbent'];key=after['keys'][inc] if inc is not None else None
        if key==self.stable_key:self.stable_count+=1
        else:self.stable_key=key;self.stable_count=1
        self.bad_history.append(any(bad));self.fresh_feedback+=int(fresh)
        self.stale_rounds=0 if fresh else self.stale_rounds+1
        if inc is not None and after['gp_safe'][inc] and after['rates'][inc]<self.best_direct_rate-1e-12:
            self.best_direct_rate=float(after['rates'][inc]);self.last_rate_improvement=t+1
            if fresh and self.state=='EVIDENCE_PAUSE' and self.held_key is not None and key!=self.held_key:
                self._transition('SEARCH',t,'new_feedback_certified_smaller_incumbent')
                self.resume_events.append(dict(round=t+1,reason='new_feedback_certified_smaller_incumbent',cleared_gp=False))
        if self.last_reason in ('safe_expander','safe_minimizer') and not fresh:
            self.duplicate_version[sample['action']]=self.store.version
        # Replayed feedback is never counted as an independent confirmation.
        if sample['token'] not in self.bad_tokens:
            self.bad_tokens.add(sample['token'])
            if any(bad):self.bad_streak+=1
            elif sample['action'] not in self.guard['keys']:self.bad_streak=0
            # A successful emergency guard measurement does not erase evidence
            # that the normal operating action repeatedly fails.
            if self.bad_streak>=self.exploration['bad_confirmations'] and not self.pending:
                self._transition('SEARCH',t,'repeated_distinct_qos_failures_reopen_search')
                self.resume_events.append(dict(round=t+1,reason='repeated_distinct_qos_failures',cleared_gp=False))
                # Allow new information following a quality event, never merely
                # after a cooldown timer. Do not pretend old evidence is fresh.
                self.duplicate_version.clear();self.bad_streak=0
        return mean,bad,event,fresh,after
