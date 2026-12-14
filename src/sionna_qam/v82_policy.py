"""Causal exploration control. GP resolution and evidence-budget pauses are distinct."""
import collections
import math
import numpy as np
from lab_gp import GP, Store
from v80_common import gp_profile
from v80_policy import Controller as PeriodicController, bounds


def optimistic_improvements(snap, thresholds, epsilon_c=0.):
    """Use only online GP bounds, never the evaluator's reference or true channel."""
    n=len(snap['keys']);inc=snap['incumbent']
    if inc is None:return np.zeros(n,dtype=bool)
    p,a,d=thresholds
    lower_rate=snap['rates'] < snap['rates'][inc]-epsilon_c/96-1e-12
    return lower_rate & (snap['upper'][:,0]>=p) & (snap['upper'][:,1]>=a) & (snap['lower'][:,2]<=d)


def config(name, kind, **overrides):
    c=dict(name=name,kind=kind,stable_window=16,min_search_rounds=24,min_incumbent_draws=2,
        min_fresh_feedback=6,epsilon_c=0.,query_budget=40,stale_patience=24,
        review_interval=60,duplicate_limit=2,duplicate_cooldown=25,latch_guard=False)
    c.update(overrides);return c


def configurations(budget='research'):
    fixed=[config('periodic_v81','periodic'),config('backoff_only','backoff'),config('gp_resolution_only','gp_only')]
    pairs=[(24,16)] if budget=='smoke' else [(24,16),(40,16),(40,24),(64,24)]
    return fixed+[config(f'adaptive_q{q}_w{w}','adaptive',query_budget=q,stable_window=w,
                         stale_patience=max(24,w),review_interval=60 if q<=40 else 80) for q,w in pairs]


class AdaptiveController(PeriodicController):
    def __init__(self,*args,exploration=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.exploration=exploration or config('periodic_v81','periodic')
        if self.exploration['kind'] not in ('periodic','backoff','gp_only','adaptive'):raise ValueError('Unknown exploration policy')
        self.transitions=[];self.pause_events=[];self.hold_guard=False
        self.decision_meta={};self._epoch(0)
        self.gate_ready=False

    def _epoch(self,t):
        self.state='SEARCH';self.epoch_start=t;self.stable_key=None;self.stable_count=0
        self.bad_history=collections.deque(maxlen=self.exploration['stable_window'])
        self.fresh_feedback=0;self.stale_rounds=0;self.exploration_attempts=0
        self.duplicates=collections.Counter();self.blocked_until={};self.last_pause=t
        self.last_review=t;self.last_reason='';self.hold_guard=False

    def _transition(self,state,t,reason):
        if state!=self.state:
            self.transitions.append(dict(round=t+1,old=self.state,new=state,reason=reason))
            if state in ('GP_RESOLVED','EVIDENCE_PAUSE'):
                self.pause_events.append(dict(round=t+1,state=state,reason=reason));self.last_pause=t;self.last_review=t
            self.state=state

    def _ready(self,snap,t):
        ix=snap['incumbent']
        if ix is None:return False
        c=self.exploration;key=snap['keys'][ix]
        return (snap['rates'][ix]<.5-1e-12 and bool(snap['gp_safe'][ix])
            and t-self.epoch_start>=c['min_search_rounds']
            and self.stable_key==key and self.stable_count>=c['stable_window']
            and len(self.bad_history)>=c['stable_window'] and not any(self.bad_history)
            and self.fresh_feedback>=c['min_fresh_feedback']
            and self.store.groups.get(key,{}).get('count',0)>=c['min_incumbent_draws'])

    def _choose(self,snap,t):
        counts=np.array([self.store.groups.get(k,{}).get('count',0) for k in snap['keys']])
        active=snap['safe']&(snap['expanders']|snap['minimizers'])&(counts<self.capacity)
        available=active & np.array([t>=self.blocked_until.get(k,-1) for k in snap['keys']])
        ids=np.flatnonzero(available)
        if not len(ids):return snap['incumbent'],'exploit_no_available_information',int(active.sum())
        ix=int(max(ids,key=lambda i:(snap['score'][i]/math.sqrt(1+counts[i])/(1+self.duplicates[snap['keys'][i]]),
                                    snap['gain'][i],-snap['rates'][i])))
        return ix,('safe_expander' if snap['expanders'][ix] else 'safe_minimizer'),int(active.sum()-available.sum())

    def _metadata(self,snap,reason,blocked=0):
        possible=optimistic_improvements(snap,self.thresholds,self.exploration['epsilon_c'])
        return dict(exploration_policy=self.exploration['name'],exploration_state=self.state,
            optimistic_lower_rate_candidates=int(possible.sum()),stable_incumbent_rounds=self.stable_count,
            exploratory_attempts_since_reset=self.exploration_attempts,
            fresh_feedback_since_reset=self.fresh_feedback,consecutive_nonfresh_rounds=self.stale_rounds,
            backoff_unavailable_candidates=blocked,safety_guard_latched=self.hold_guard,
            exploration_paused=self.state in ('GP_RESOLVED','EVIDENCE_PAUSE'),
            gp_resolution_claim=self.state=='GP_RESOLVED',
            resolution_gate_ready=bool(self.gate_ready),
            resolution_scope='conditional empirical online-GP finite-grid statement; evidence pause is not optimality')

    def decide(self,t):
        c=self.exploration
        if c['kind']=='periodic':
            key,reason,snap=super().decide(t)
            if self.last_reset_applied:self._epoch(t)
            self.state='PERIODIC';self.last_reason=reason
            self.decision_meta=self._metadata(snap,reason)
            return key,reason,snap
        self.last_reset_applied=False
        if self.pending:
            self.gp=GP(self.actions,self.prior,gp_profile(self.candidate));self.store=Store()
            self.pending=False;self.last_reset=t;self.reanchor=3;self.watchdog=0
            self.resets.append(t+1);self.last_reset_applied=True
            old=self.state;self._epoch(t)
            self.transitions.append(dict(round=t+1,old=old,new='SEARCH',reason='causal_reset_after_feedback'))
        snap=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=True)
        if snap['incumbent'] is None:raise RuntimeError('No safe candidate including prequalified guard')
        ready=self._ready(snap,t)
        self.gate_ready=bool(ready)
        possible=optimistic_improvements(snap,self.thresholds,c['epsilon_c'])
        if self.hold_guard:self._transition('SAFETY_HOLD',t,'measured_violation_latched_until_causal_reset')
        elif c['kind'] in ('adaptive','gp_only'):
            if ready and not possible.any():self._transition('GP_RESOLVED',t,'no_optimistically_feasible_better_rate')
            elif self.state=='GP_RESOLVED':self._transition('SEARCH',t,'online_bounds_or_incumbent_changed')
            if c['kind']=='adaptive' and ready and self.state=='SEARCH' and (
                    self.exploration_attempts>=c['query_budget'] or self.stale_rounds>=c['stale_patience']):
                self._transition('EVIDENCE_PAUSE',t,'stable_safe_incumbent_with_unresolved_budget_or_duplicate_limit')
            if self.state=='EVIDENCE_PAUSE' and not ready:self._transition('SEARCH',t,'incumbent_or_safety_changed')
        blocked=0
        if self.hold_guard:key=self.guard['key'];reason='latched_guard_hold'
        elif self.reanchor:key=self.guard['key'];reason='three_round_reanchor';self.reanchor-=1
        elif self.watchdog:key=self.guard['key'];reason='violation_watchdog';self.watchdog-=1
        elif self.state=='GP_RESOLVED':key=snap['keys'][snap['incumbent']];reason='exploit_gp_resolved'
        elif self.state=='EVIDENCE_PAUSE' and t-self.last_review<c['review_interval']:
            key=snap['keys'][snap['incumbent']];reason='exploit_evidence_pause'
        else:
            review=self.state=='EVIDENCE_PAUSE'
            explore=review or t-self.last_reset<int(self.phase_budget*self.candidate['explore_fraction']) or t%5==0
            if explore:
                ix,reason,blocked=self._choose(snap,t)
                if review:self.last_review=t;reason='review_'+reason
            else:ix=snap['incumbent'];reason='exploit_incumbent'
            key=snap['keys'][ix]
        if 'safe_expander' in reason or 'safe_minimizer' in reason:self.exploration_attempts+=1
        self.last_reason=reason;self.decision_meta=self._metadata(snap,reason,blocked)
        return key,reason,snap

    def observe(self,sample,t,declared_change=False):
        mean,bad,event,fresh,after=super().observe(sample,t,declared_change)
        key=after['keys'][after['incumbent']] if after['incumbent'] is not None else None
        if key==self.stable_key:self.stable_count+=1
        else:self.stable_key=key;self.stable_count=1
        self.bad_history.append(any(bad));self.fresh_feedback+=int(fresh)
        self.stale_rounds=0 if fresh else self.stale_rounds+1
        explored='safe_expander' in self.last_reason or 'safe_minimizer' in self.last_reason
        if explored:
            arm=sample['action'];self.duplicates[arm]=0 if fresh else self.duplicates[arm]+1
            if self.duplicates[arm]>=self.exploration['duplicate_limit']:
                self.blocked_until[arm]=t+1+self.exploration['duplicate_cooldown']
        if any(bad) and self.exploration['kind']!='periodic':
            if self.exploration['latch_guard']:
                self.hold_guard=True;self._transition('SAFETY_HOLD',t,'measured_qos_violation')
            else:self._transition('SEARCH',t,'measured_qos_violation_reopens_search')
            self.stable_count=0
        return mean,bad,event,fresh,after

    def proposal(self):
        if self.hold_guard:
            return dict(action=self.guard['key'],r=.5,beta=3.8,reason='unresolved_measured_violation_guard_only')
        return super().proposal()
