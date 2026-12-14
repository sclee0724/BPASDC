"""Local SafeBO execution with explicit guard eligibility and retained no-reset GP.

CQI alarms expire empirical certificates but do not force no-reset to a seed.
Unknown actions require the unchanged GP safety bounds. Physical certificates
can supply dynamic safe seeds. No true channel/time-of-shift input is used by
decide(). Locality is a selection preference, never a fabricated certificate.
"""
import numpy as np
from v86_stability import StableController,config as previous_config
from v85_recovery import NoEligibleAction
from v84_policy import information_scores


def config():
    return dict(previous_config(),local_step_c=3,
        fallback='guard_only_if_no_admissible_nonmax_candidate',
        recovery='nearest_safe_candidate_around_retained_cursor',
        no_reset_alarm_forces_seed=False)


class LocalController(StableController):
    def __init__(self,base,stability=None):
        super().__init__(base,stability or config())
        self.cursor_c=48;self.center_key=None;self.recover_up=False
        self.started=False;self.last_query=None
        self._last_before=None;self._last_reason=None

    def _rank_near(self,raw,i):
        c=96*float(raw['rates'][i]);p,a,d=self.thresholds
        margin=min((raw['lower'][i,0]-p)/.5,(raw['lower'][i,1]-a)/.02,(d-raw['upper'][i,2]))
        return (abs(c-self.cursor_c),-margin,raw['mean'][i,2],raw['keys'][i])

    def _safe_mask(self,raw):
        return np.array([k not in self.blocked and (bool(raw['safe'][i]) or self._qualified(k))
            for i,k in enumerate(raw['keys'])])

    def operational_snapshot(self,raw):
        out=dict(raw);out['raw_safe']=raw['safe'].copy();out['raw_incumbent']=raw['incumbent']
        out['safe']=self._safe_mask(raw);ids=np.flatnonzero(out['safe'])
        current=raw['keys'].index(self.center_key) if self.center_key in raw['keys'] else None
        known=[i for i in ids if raw['rates'][i]<.5-1e-12 and self._qualified(raw['keys'][i])]
        near=[i for i in ids if raw['rates'][i]<.5-1e-12]
        if current is not None and current in ids and self._qualified(self.center_key):inc=current
        elif known:inc=min(known,key=lambda i:(raw['rates'][i],raw['mean'][i,2],raw['keys'][i]))
        elif near:inc=min(near,key=lambda i:self._rank_near(raw,i))
        else:inc=min(ids,key=lambda i:self._rank_near(raw,i)) if len(ids) else None
        out['incumbent']=int(inc) if inc is not None else None
        out['minimizers']=out['safe']&(raw['rates']<=raw['rates'][inc]+1e-12) if inc is not None else out['safe'].copy()
        out['expanders']=raw['expanders']&out['safe']
        return out

    def _available(self,raw):
        safe=self._safe_mask(raw)
        result=[]
        for i,k in enumerate(raw['keys']):
            if raw['rates'][i]>=.5-1e-12:continue
            active_cert=self._certificate(k)
            active_ok=k==self.active and (raw['safe'][i] or bool(active_cert and active_cert['passed']))
            retry_ok=k in self.blocked and self._may_probe(k) and raw['safe'][i]
            if not (safe[i] or retry_ok or active_ok):continue
            if self._qualified(k):result.append(i)
            elif self.probes<self.stability['max_probe_queries'] and (self._may_probe(k) or active_ok):result.append(i)
        return result

    def _recovery_choice(self,raw,ids):
        if not ids:return None,False
        local=[i for i in ids if abs(96*raw['rates'][i]-self.cursor_c)<=self.stability['local_step_c']+1e-10]
        pool=local or ids
        if self.recover_up:
            upward=[i for i in pool if 96*raw['rates'][i]>=self.cursor_c-1e-10]
            if upward:pool=upward
        return min(pool,key=lambda i:self._rank_near(raw,i)),not bool(local)

    def _lower_choice(self,raw,anchor,ids):
        rate=raw['rates'][anchor];step=self.stability['local_step_c']/96
        eligible=[i for i in ids if rate-step-1e-12<=raw['rates'][i]<rate-1e-12 and
            not self._qualified(raw['keys'][i])]
        if not eligible:return None
        view=dict(raw,incumbent=anchor,upper=raw['upper'].copy())
        for i,k in enumerate(raw['keys']):
            if k in self.blocked and not self._may_probe(k):view['upper'][i,0]=-np.inf
        scores=information_scores(view,self.thresholds,self.base.exploration['utility_cost_weight'])
        eligible=[i for i in eligible if scores[i]>=self.stability['min_information']]
        return max(eligible,key=lambda i:(scores[i],raw['gain'][i],-raw['rates'][i])) if eligible else None

    def _start(self,key,t,anchor):
        self.active=key;self.active_queries=0;self.tried.add((self.epoch,key))
        self._window_id=f'e{self.epoch}:{key}:r{t+1}'
        self.events.append(dict(kind='confirmation_start',round=t+1,action=key,epoch=self.epoch,
            window_id=self._window_id,rollback_anchor=anchor,retry_of_excluded=key in self.blocked))

    def decide(self,t):
        original,original_reason,raw=self.base.decide(t)
        if self.base.last_reset_applied:
            self.cursor_c=48;self.center_key=None;self.recover_up=False
        self._is_validation=False;self._is_revalidation=False
        if self.active is not None:
            i=raw['keys'].index(self.active);cert=self._certificate(self.active)
            if not (raw['safe'][i] or bool(cert and cert['passed'])):
                self._ban(self.active,t,'lost_original_GP_eligibility',timing='decision')
                self._end(t,'GP_eligibility_lost')
        op=self.operational_snapshot(raw)
        if op['incumbent'] is None:raise NoEligibleAction('No GP/empirical safe candidate or unfailed guard')
        ids=self._available(raw)
        known=[i for i in ids if self._qualified(raw['keys'][i])]
        widened=False;initial=not self.started;reset_anchor=original_reason=='three_round_reanchor'
        cursor_before=float(self.cursor_c)
        if initial or reset_anchor:
            key=self.guard['key'] if initial else original
            if key in self.blocked:raise NoEligibleAction('Initialization/reset guard has measured failure')
            reason='initial_safe_seed' if initial else 'causal_reset_reanchor'
            self.started=True
        elif self.active is not None and self.probes<self.stability['max_probe_queries']:
            key=self.active;reason='confirm_local_safe_candidate'
        elif self.recover_up and known:
            ix=min(known,key=lambda i:self._rank_near(raw,i));key=raw['keys'][ix]
            reason='rollback_verified_local';self.center_key=key;self.cursor_c=96*raw['rates'][ix]
        elif self.center_key is not None and self._qualified(self.center_key) and self.center_key not in self.blocked:
            anchor=raw['keys'].index(self.center_key)
            lower_known=[i for i in known if raw['rates'][i]<raw['rates'][anchor]-1e-12]
            if lower_known:
                anchor=min(lower_known,key=lambda i:(raw['rates'][i],raw['mean'][i,2]))
                self.center_key=raw['keys'][anchor];self.cursor_c=96*raw['rates'][anchor]
            ix=self._lower_choice(raw,anchor,ids)
            if ix is None:key=self.center_key;reason='hold_verified_local'
            else:key=raw['keys'][ix];reason='confirm_local_safe_candidate'
        else:
            ix,widened=self._recovery_choice(raw,ids)
            if ix is None:
                # Do not pretend a budget exhausted safe GP candidate is absent.
                unknown_safe=[i for i,k in enumerate(raw['keys']) if raw['rates'][i]<.5-1e-12 and
                    raw['safe'][i] and k not in self.blocked and (self.epoch,k) not in self.tried]
                if unknown_safe and self.probes>=self.stability['max_probe_queries']:
                    raise NoEligibleAction('Safe nonmax candidates remain but physical-confirmation budget is exhausted')
                guards=[i for i,k in enumerate(raw['keys']) if k in self.guard['keys'] and op['safe'][i]]
                if not guards:raise NoEligibleAction('No admissible nonmax candidate or unfailed guard')
                ix=min(guards,key=lambda i:(raw['mean'][i,2],raw['keys'][i]));key=raw['keys'][ix]
                reason='guard_no_admissible_nonmax_candidate'
            else:
                key=raw['keys'][ix]
                reason='hold_verified_local' if self._qualified(key) else 'confirm_local_safe_candidate'
        if reason=='confirm_local_safe_candidate':
            if self.active is None:self._start(key,t,self.center_key)
            self._is_validation=True;self._is_revalidation=key in self.blocked
            if self._is_revalidation:reason='revalidate_after_observed_improvement'
            self.active_queries+=1;self.probes+=1
        if original_reason in ('safe_expander','safe_minimizer'):
            self.base.exploration_attempts-=1;self.base.arm_attempts[original]-=1
        if self._is_validation:
            self.base.exploration_attempts+=1;self.base.arm_attempts[key]+=1
        self.base.last_reason=reason;self.last_query=key;self._last_reason=reason
        q=raw['keys'].index(key);cert=self._certificate(key)
        empirical=bool(cert and cert['passed'] and (self._is_validation or self._qualified(key)))
        ismax=abs(raw['rates'][q]-.5)<1e-12
        self.decision_meta=dict(self.base.decision_meta,original_proposed_action=original,
            original_proposed_reason=original_reason,safety_epoch=self.epoch,
            exploration_policy='V87_local_no_forced_guard',exploration_state='SEARCH' if self._is_validation else 'EVIDENCE_PAUSE',
            exploration_paused=not self._is_validation,gp_resolution_claim=False,
            bo_state_scope='Retained GP; local candidate choice; explicit physical-feedback certificates',
            is_confirmation=self._is_validation,is_revalidation=self._is_revalidation,
            query_quarantined_before_action=key in self.blocked,
            selected_operational_eligible=bool(op['safe'][q]),
            selected_current_empirical_certificate=empirical,selected_current_certificate=cert if empirical else None,
            selected_current_empirical_panels=len(self.panels.get(key,{})),
            selected_safety_source='original_GP_or_prequalified_guard' if raw['safe'][q] else 'current_empirical_dynamic_safe_seed',
            rollback_certificate=self._certificate(self.center_key),
            local_anchor_available=bool(self.center_key and self._qualified(self.center_key)),
            rollback_anchor=self.center_key,operational_incumbent_before=op['keys'][op['incumbent']],
            local_cursor_c_before=cursor_before,local_radius_c=self.stability['local_step_c'],
            local_radius_widened=widened,admissible_nonmax_count=len(ids),
            GP_safe_nonmax_count=sum(bool(raw['safe'][i]) and float(raw['rates'][i])<.5-1e-12 and k not in self.blocked for i,k in enumerate(raw['keys'])),
            query_distance_c=abs(96*float(raw['rates'][q])-cursor_before),
            max_R_reason=reason if ismax else None,initialization_action=initial,
            reset_reanchor_action=reset_anchor,forced_seed_by_no_reset_alarm=False,
            quarantine_count_before=len(self.blocked),quarantined_keys_before=sorted(self.blocked),
            confirmation_window=self._window_id,confirmation_attempt=self.active_queries if self._is_validation else 0,
            probe_queries_in_epoch=self.probes,periodic_retry=False)
        self._last_before=dict(cursor=cursor_before,epoch=self.epoch)
        return key,reason,op

    def observe(self,sample,t,declared_change=False):
        # Shared V86 accounting/certificates, but no alarm-forced no-reset seed.
        mean,bad,event,fresh,_=super().observe(sample,t,False)
        self.rollback_pending=False
        key=sample['action'];c=int(key.split('_')[0][1:])
        if any(bad):
            if c<48:self.cursor_c=c
            if self.center_key==key:self.center_key=None
            self.recover_up=True
        elif self._qualified(key) and c<48:
            self.center_key=key;self.cursor_c=c;self.recover_up=False
        if event.get('alarm'):
            # Old empirical certificates expire for both methods. The raw GP,
            # failed-action veto and no-reset locality cursor are not discarded.
            self.center_key=None
            if c<48:self.cursor_c=c
            self.recover_up=not self.observation_meta['cqi_improvement_event']
        after=self.operational_snapshot(bounds_now(self))
        self.observation_meta.update(local_cursor_c_after=float(self.cursor_c),
            alarm_forced_seed=False,GP_store_observations=len(self.base.store.rows),
            GP_store_version=self.base.store.version,
            no_reset_GP_history_retained=self.method=='no_reset')
        return mean,bad,event,fresh,after


def bounds_now(controller):
    from v80_policy import bounds
    return bounds(controller.gp,controller.store,controller.thresholds,controller.n,
        controller.guard,controller.candidate,expansion=False)
