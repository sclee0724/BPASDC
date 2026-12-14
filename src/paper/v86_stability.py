"""Shared physical-feedback safety layer; no timer-driven return to a failed arm.

Both no_reset and detected_reset use this exact layer. Only the inner reset
method may replace the GP/store. CQI alarms invalidate local rollback evidence
for both methods, without deleting the no-reset GP history. Every confirmation
query is transmitted, charged and counted if its measured QoS fails.
"""
import collections
import numpy as np
from v80_policy import bounds
from v84_policy import information_scores
from v85_recovery import NoEligibleAction, panel_certificate


def config():
    return dict(min_panels=2,max_window_queries=6,beta=3.2,local_step_c=6,
        max_probe_queries=96,cqi_improvement_db=1.,min_information=.05,periodic_retry=False,
        failed_action_scope='rate_and_decoder_mode',
        retry_trigger='observed_CQI_improvement_only',
        fallback='smallest_current_empirically_certified_dynamic_seed_else_prequalified_guard')


class StableController:
    def __init__(self,base,stability=None):
        if base.method not in ('no_reset','detected_reset'):
            raise ValueError('Same stability layer is required for no-reset and detected reset')
        self.base=base;self.stability=dict(stability or config())
        c=self.stability
        if c['min_panels']<2 or c['max_window_queries']<c['min_panels'] or not 1<=c['local_step_c']<=48:
            raise ValueError('Invalid physical confirmation budgets')
        if c['max_probe_queries']<c['max_window_queries'] or c['periodic_retry']:
            raise ValueError('A bounded, event-driven search is required')
        # The old fail -> two max-R rounds -> same failed arm loop is replaced.
        # A missing local certificate still causes an explicit guard fallback.
        self.base.watchdog_budget=0;self.base.watchdog=0
        self.epoch=0;self.panels={};self.certificates={};self.blocked={}
        self.tried=set();self.active=None;self.active_queries=0;self.probes=0
        self.improvement_epoch=-1;self.events=[];self.release_events=[];self.quarantine_events=[]
        self.validation_events=[];self.decision_meta={};self.observation_meta={}
        self._is_validation=False;self._is_revalidation=False;self._window_id=None
        self.last_operational=None;self.failed_last=None;self.rollback_pending=False

    def __getattr__(self,name):return getattr(self.base,name)

    def seed(self,samples):
        self.base.seed(samples)
        # The globally prequalified guard is available even before online
        # local confirmation. Seeds are not extra independent images/panels.

    def _certificate(self,key):return self.certificates.get(key)

    def _qualified(self,key):
        cert=self._certificate(key)
        return bool(cert and cert['passed'] and len(self.panels.get(key,{}))>=self.stability['min_panels'])

    def operational_snapshot(self,raw):
        out=dict(raw);out['raw_safe']=raw['safe'].copy();out['raw_incumbent']=raw['incumbent']
        # Direct current measurements may provide a dynamic safe seed even
        # when a stale stationary GP rejects them. This never makes an unseen
        # candidate safe. Unknown candidates still require raw GP eligibility.
        out['safe']=np.array([k not in self.blocked and
            ((raw['safe'][i] and k in self.guard['keys']) or self._qualified(k))
            for i,k in enumerate(raw['keys'])])
        ids=np.flatnonzero(out['safe'])
        out['incumbent']=int(min(ids,key=lambda i:(raw['rates'][i],raw['mean'][i,2],raw['keys'][i]))) if len(ids) else None
        out['minimizers']=out['safe'] & (raw['rates']<=raw['rates'][out['incumbent']]+1e-12) if len(ids) else out['safe'].copy()
        out['expanders']=raw['expanders'] & out['safe']
        return out

    def _end(self,t,status):
        if self.active is None:return
        event=dict(kind='confirmation_end',round=t+1,action=self.active,epoch=self.epoch,
            window_id=self._window_id,status=status,queries=self.active_queries,
            distinct_tokens=len(self.panels.get(self.active,{})),certificate=self._certificate(self.active))
        self.events.append(event);self.validation_events.append(event)
        self.active=None;self.active_queries=0;self._window_id=None

    def _ban(self,key,t,reason,token=None,timing='observation'):
        self.blocked[key]=dict(epoch=self.epoch,round=t+1,reason=reason)
        self.panels.pop(key,None);self.certificates.pop(key,None)
        event=dict(kind='exclude',round=t+1,action=key,epoch=self.epoch,reason=reason,failure_token=token,timing=timing)
        self.events.append(event);self.quarantine_events.append(event)

    def _may_probe(self,key):
        if (self.epoch,key) in self.tried:return False
        if key not in self.blocked:return True
        # A clock, a successful large-R packet or a new noise token cannot
        # alone grant a retry of the same known-failing candidate.
        return self.improvement_epoch==self.epoch and self.blocked[key]['epoch']<self.epoch

    def _nominate(self,raw,op):
        if self.probes>=self.stability['max_probe_queries']:return None
        inc=op['incumbent'];rate=raw['rates'][inc];step=self.stability['local_step_c']/96
        ids=[i for i,k in enumerate(raw['keys']) if raw['safe'][i] and
            rate-step-1e-12<=raw['rates'][i]<rate-1e-12 and self._may_probe(k) and
            not self._qualified(k)]
        if not ids:return None
        # Same online GP covariance and information heuristic. No full-grid
        # measurement, true channel label or posthoc optimum is read here.
        view=dict(raw,incumbent=inc)
        view['upper']=raw['upper'].copy();view['lower']=raw['lower'].copy()
        for j,k in enumerate(raw['keys']):
            if k in self.blocked and not self._may_probe(k):view['upper'][j,0]=-np.inf
        scores=information_scores(view,self.thresholds,self.base.exploration['utility_cost_weight'])
        ids=[i for i in ids if scores[i]>=self.stability['min_information']]
        if not ids:return None
        return int(max(ids,key=lambda i:(scores[i],raw['gain'][i],-raw['rates'][i],raw['keys'][i])))

    def decide(self,t):
        original,original_reason,raw=self.base.decide(t)
        op=self.operational_snapshot(raw);inc=op['incumbent']
        if inc is None:raise NoEligibleAction('No current local certificate or unfailed prequalified guard')
        anchor=op['keys'][inc];key=anchor;reason='hold_verified_local' if anchor not in self.guard['keys'] else 'guard_no_local_certificate'
        self._is_validation=False;self._is_revalidation=False
        if self.active is not None and not (raw['safe'][raw['keys'].index(self.active)] or
                bool(self._certificate(self.active) and self._certificate(self.active)['passed'])):
            self._ban(self.active,t,'lost_original_GP_eligibility',timing='decision');self._end(t,'GP_eligibility_lost')
        if original_reason=='three_round_reanchor' and original not in self.blocked:
            key=original;reason='causal_reset_reanchor';self.rollback_pending=False
        elif self.rollback_pending:
            # One real transmission at the verified anchor before another BO
            # candidate. This is not the old two-round forced maximum-R timer.
            reason='rollback_verified_local' if anchor not in self.guard['keys'] else 'rollback_prequalified_guard'
            self.rollback_pending=False
        else:
            if self.active is None:
                ix=self._nominate(raw,op)
                if ix is not None:
                    self.active=raw['keys'][ix];self.active_queries=0
                    self.tried.add((self.epoch,self.active));self._window_id=f'e{self.epoch}:{self.active}:r{t+1}'
                    self.events.append(dict(kind='confirmation_start',round=t+1,action=self.active,
                        epoch=self.epoch,window_id=self._window_id,rollback_anchor=anchor,
                        retry_of_excluded=self.active in self.blocked))
            if self.active is not None and self.probes<self.stability['max_probe_queries']:
                key=self.active;reason='confirm_GP_safe_candidate';self._is_validation=True
                self._is_revalidation=key in self.blocked
                if self._is_revalidation:reason='revalidate_after_observed_improvement'
                self.active_queries+=1;self.probes+=1
        # Inner BO bookkeeping must describe the action actually executed.
        if original_reason in ('safe_expander','safe_minimizer'):
            self.base.exploration_attempts-=1;self.base.arm_attempts[original]-=1
        if self._is_validation:
            self.base.exploration_attempts+=1;self.base.arm_attempts[key]+=1
        self.base.last_reason=reason;self.last_operational=anchor
        cert=self._certificate(anchor)
        selected_cert=self._certificate(key)
        physical_eligible=bool(selected_cert and selected_cert['passed'] and
            (self._is_validation or self._qualified(key)))
        raw_eligible=bool(raw['safe'][raw['keys'].index(key)])
        self.decision_meta=dict(self.base.decision_meta,original_proposed_action=original,
            original_proposed_reason=original_reason,supervisor_enabled=True,
            safety_epoch=self.epoch,is_confirmation=self._is_validation,is_revalidation=self._is_revalidation,
            query_quarantined_before_action=key in self.blocked,
            selected_operational_eligible=key not in self.blocked and bool(op['safe'][raw['keys'].index(key)]),
            operational_incumbent_before=anchor,rollback_anchor=anchor,
            rollback_certificate=cert,local_anchor_available=anchor not in self.guard['keys'],
            selected_current_empirical_certificate=physical_eligible,
            selected_current_certificate=selected_cert if physical_eligible else None,
            selected_current_empirical_panels=len(self.panels.get(key,{})),
            selected_safety_source='original_GP_or_prequalified_guard' if raw_eligible else 'current_empirical_dynamic_safe_seed',
            max_R_reason=reason if abs(raw['rates'][raw['keys'].index(key)]-.5)<1e-12 else None,
            quarantine_count_before=len(self.blocked),quarantined_keys_before=sorted(self.blocked),
            confirmation_window=self._window_id,confirmation_attempt=self.active_queries if self._is_validation else 0,
            probe_queries_in_epoch=self.probes,periodic_retry=False,
            exploration_policy='V86_shared_feedback_stability',
            exploration_state='SEARCH' if self._is_validation else 'EVIDENCE_PAUSE',
            exploration_paused=not self._is_validation,gp_resolution_claim=False,
            resolution_scope='Operational pause only; never a global optimality or formal safety guarantee',
            bo_state_scope='Inner GP and SafeBO unchanged; shared physical-feedback selection/rollback layer')
        return key,reason,op

    def observe(self,sample,t,declared_change=False):
        mean,bad,event,fresh,raw=self.base.observe(sample,t,False)
        # Old Controller.observe must not queue a blind two-round max-R return.
        self.base.watchdog=0
        key=sample['action'];released=False;release_cert=None
        if any(bad):
            self._end(t,'measured_QoS_failure');self._ban(key,t,'measured_QoS_failure',sample['token']);self.failed_last=key;self.rollback_pending=True
        else:
            panels=self.panels.setdefault(key,{})
            panels.setdefault(sample['token'],sample)
            cert=panel_certificate(panels,self.thresholds,self.stability['beta'])
            self.certificates[key]=cert
            if self._is_validation and len(panels)>=self.stability['min_panels'] and cert['passed']:
                if key in self.blocked:
                    self.blocked.pop(key);released=True;release_cert=cert
                    ev=dict(kind='release',round=t+1,action=key,epoch=self.epoch,
                        distinct_tokens=len(panels),certificate=cert)
                    self.release_events.append(ev);self.events.append(ev)
                self._end(t,'empirical_certificate_passed')
            elif self._is_validation and (self.active_queries>=self.stability['max_window_queries'] or self.probes>=self.stability['max_probe_queries']):
                self._end(t,'finite_evidence_insufficient');self._ban(key,t,'finite_evidence_insufficient');self.rollback_pending=True
        changed=bool(event.get('alarm'))
        center=event.get('detector_center');link=sample.get('telemetry')
        improved=bool(changed and center is not None and link is not None and
            float(link[0])-float(center[0])>=self.stability['cqi_improvement_db'])
        if changed:
            self._end(t,'received_CQI_change');self.epoch+=1
            self.panels={};self.certificates={};self.probes=0;self.rollback_pending=True
            if improved:self.improvement_epoch=self.epoch
            self.events.append(dict(kind='received_CQI_change',round=t+1,epoch=self.epoch,
                improvement=improved,GP_reset_requested=self.method=='detected_reset',
                note='Local certificates expired; no-reset GP/store retained'))
        after=self.operational_snapshot(raw)
        self.observation_meta=dict(safety_epoch_after=self.epoch,
            quarantine_count_after=len(self.blocked),quarantined_keys_after=sorted(self.blocked),
            quarantined_after_observation=key in self.blocked,released_after_observation=released,
            release_certificate=release_cert,cqi_improvement_event=improved,
            certificate_expiry_event=changed,raw_gp_incumbent_after=raw['keys'][raw['incumbent']] if raw['incumbent'] is not None else None,
            confirmations_distinct_tokens=len(self.panels.get(key,{})),
            no_reset_GP_history_retained=self.method=='no_reset',watchdog_timer_remaining=self.base.watchdog)
        return mean,bad,event,fresh,after

    def proposal(self):
        raw=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=False,beta=3.8)
        final_cert={k:panel_certificate(v,self.thresholds,3.8) for k,v in self.panels.items() if len(v)>=self.stability['min_panels']}
        safe=np.array([k not in self.blocked and (k in self.guard['keys'] or
            (self._qualified(k) and (raw['gp_safe'][i] or final_cert[k]['passed'])))
            for i,k in enumerate(raw['keys'])])
        ids=np.flatnonzero(safe)
        i=int(min(ids,key=lambda i:(raw['rates'][i],raw['mean'][i,2],raw['keys'][i]))) if len(ids) else None
        if i is None:return dict(action=None,r=None,beta=3.8,reason='no_current_certificate')
        return dict(action=raw['keys'][i],r=float(raw['rates'][i]),beta=3.8,
            empirical_certificate=final_cert.get(raw['keys'][i]),safety_epoch=self.epoch,
            eligibility='original_GP_and_current_empirical_or_beta3.8_current_empirical_seed_or_prequalified_guard')
