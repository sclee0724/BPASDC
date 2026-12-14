"""Causal recovery supervisor around the unchanged V84 EventController.

No GP reset or observation deletion. Normal operation vetoes quarantined
(R, decoder mode) actions. Revalidation is a labelled, charged physical query,
requires the original GP safety eligibility, and may still violate measured
QoS. One revalidation window per action per observed improvement generation
prevents the old failed-R/guard loop, including after a transient release.
"""
import numpy as np
from lab_data import certificate
from v80_policy import bounds


class NoEligibleAction(RuntimeError):pass


def config():
    return dict(min_anchor_tokens=2,min_validation_tokens=2,max_validation_queries=6,
        min_wait_rounds=4,cqi_improvement_db=1.,beta=3.2,
        retry_trigger='one_initial_window_then_observed_cqi_improvement',
        quarantine_scope='rate_and_decoder_mode')


def panel_certificate(samples,thresholds,beta,*,accuracy_beta=None,psnr_beta=None):
    """Average matched images across distinct panels, never multiply image n."""
    rows=list(samples.values())
    if not rows:return None
    if any(tuple(s['ids'])!=tuple(rows[0]['ids']) for s in rows):raise ValueError('Revalidation image alignment changed')
    sample=dict(rows[0],values=np.mean([s['values'] for s in rows],axis=0),
        latency=float(np.mean([s['latency'] for s in rows])),
        latency_sem=float(max(s['latency_sem'] for s in rows)))
    return certificate(sample,thresholds,beta,accuracy_beta=accuracy_beta,psnr_beta=psnr_beta)


class RecoveryController:
    def __init__(self,base,recovery=None):
        if base.method!='no_reset':raise ValueError('Recovery supervisor requires an unchanged no-reset GP')
        self.base=base;self.recovery=config() if recovery is None else dict(recovery)
        for key in ('min_anchor_tokens','min_validation_tokens','max_validation_queries'):
            if self.recovery[key]<2:raise ValueError('Require at least two distinct panels and bounded attempts')
        if self.recovery['min_wait_rounds']<0:raise ValueError('Invalid wait')
        self.blocked={};self.tried_generation={};self.generation=0
        self.anchor={};self.active=None;self.buffer={};self.window_attempts=0
        self.events=[];self.quarantine_events=[];self.release_events=[];self.validation_events=[]
        self.incident=0;self.decision_meta={};self.observation_meta={};self._chosen=None
        self._is_validation=False;self._anchor_key=None;self._window_id=None

    def __getattr__(self,name):return getattr(self.base,name)

    def operational_snapshot(self,snap):
        out=dict(snap);out['raw_safe']=snap['safe'].copy();out['raw_incumbent']=snap['incumbent']
        out['safe']=snap['safe'] & np.array([k not in self.blocked for k in snap['keys']])
        ids=np.flatnonzero(out['safe'])
        out['incumbent']=int(min(ids,key=lambda i:(snap['rates'][i],snap['mean'][i,2],snap['keys'][i]))) if len(ids) else None
        out['expanders']=snap['expanders'] & out['safe']
        out['minimizers']=out['safe'] & (snap['rates']<=snap['rates'][out['incumbent']]+1e-12) if len(ids) else out['safe'].copy()
        return out

    def _anchor_ready(self):
        for key,panels in sorted(self.anchor.items()):
            cert=panel_certificate(panels,self.thresholds,self.recovery['beta'])
            if key not in self.blocked and len(panels)>=self.recovery['min_anchor_tokens'] and cert['passed']:
                return key,cert
        return None,None

    def _close(self,t,status,cert=None):
        if self.active is None:return
        ev=dict(round=t+1,action=self.active,window_id=self._window_id,generation=self.generation,
            status=status,queries=self.window_attempts,distinct_tokens=len(self.buffer),certificate=cert)
        self.validation_events.append(ev);self.events.append(dict(kind='validation_end',**ev))
        self.active=None;self.buffer={};self.window_attempts=0;self._window_id=None

    def decide(self,t):
        key,reason,raw=self.base.decide(t);original_key=key;original_reason=reason
        snap=self.operational_snapshot(raw);inc=snap['incumbent']
        if inc is None:raise NoEligibleAction('All GP/guard-eligible actions are quarantined')
        normal_key=snap['keys'][inc]
        # Preserve the common emergency-watchdog intervention before testing.
        emergency=reason in ('violation_watchdog','three_round_reanchor')
        if key in self.blocked:key=normal_key;reason='quarantine_fallback'
        self._is_validation=False;self._anchor_key=None
        if self.active is not None and not bool(raw['safe'][raw['keys'].index(self.active)]):
            self._close(t,'suspended_gp_no_longer_safe')
        if not emergency:
            if self.active is None:
                anchor_key,anchor_cert=self._anchor_ready()
                eligible=[]
                for candidate,entry in self.blocked.items():
                    ix=raw['keys'].index(candidate)
                    if (anchor_key is not None and t-entry['blocked_at']>=self.recovery['min_wait_rounds']
                            and self.tried_generation.get(candidate,-1)<self.generation
                            and raw['safe'][ix] and raw['rates'][ix]<snap['rates'][inc]-1e-12):eligible.append(candidate)
                if eligible:
                    # Validate near the currently usable boundary before a distant, lower R.
                    self.active=max(eligible,key=lambda k:(int(k.split('_')[0][1:]),k.endswith('_quality'),k))
                    self.tried_generation[self.active]=self.generation
                    self.buffer={};self.window_attempts=0
                    self._window_id=f'{self.active}:g{self.generation}:r{t+1}'
                    self._anchor_key=anchor_key
                    ev=dict(kind='validation_start',round=t+1,action=self.active,window_id=self._window_id,
                        generation=self.generation,anchor=anchor_key,anchor_certificate=anchor_cert)
                    self.events.append(ev)
            if self.active is not None:
                key=self.active;reason='quarantine_revalidation';self._is_validation=True;self.window_attempts+=1
        # Vetoed BO proposals are not counted as transmitted BO probes.
        if key!=original_key or reason!=original_reason:
            if original_reason in ('safe_expander','safe_minimizer'):
                self.base.exploration_attempts-=1;self.base.arm_attempts[original_key]-=1
            self.base.last_reason=reason
        self._chosen=key
        self.decision_meta=dict(self.base.decision_meta,original_proposed_action=original_key,
            original_proposed_reason=original_reason,supervisor_enabled=True,
            query_quarantined_before_action=key in self.blocked,is_revalidation=self._is_validation,
            selected_operational_eligible=key not in self.blocked,
            quarantine_count_before=len(self.blocked),quarantined_keys_before=sorted(self.blocked),
            revalidation_generation=self.generation,revalidation_window=self._window_id,
            revalidation_attempt=self.window_attempts if self._is_validation else 0,
            revalidation_anchor=self._anchor_key,
            raw_gp_incumbent_before=raw['keys'][raw['incumbent']],
            operational_incumbent_before=normal_key,
            exploratory_attempts_since_reset=self.base.exploration_attempts,
            underlying_information_score=self.base.decision_meta.get('information_score'),
            information_score=self.base.decision_meta.get('information_score') if key==original_key and reason==original_reason else None,
            bo_state_scope='unchanged inner controller, before supervisor veto')
        return key,reason,snap

    def observe(self,sample,t,declared_change=False):
        mean,bad,event,fresh,raw=self.base.observe(sample,t,False)
        released=False;release_cert=None
        if any(bad):
            if sample['action'] not in self.blocked:
                self.incident+=1
                self.blocked[sample['action']]=dict(blocked_at=t,incident=self.incident,
                    failure_token=sample['token'],generation=self.generation)
                ev=dict(kind='quarantine',round=t+1,action=sample['action'],incident=self.incident,
                    generation=self.generation,failure_token=sample['token'],mean=mean.tolist(),violations=bad)
                self.quarantine_events.append(ev);self.events.append(ev)
            self.anchor={}
            if self._is_validation:self._close(t,'failed_measured_qos')
        elif self._is_validation:
            self.buffer.setdefault(sample['token'],sample)
            cert=panel_certificate(self.buffer,self.thresholds,self.recovery['beta'])
            if len(self.buffer)>=self.recovery['min_validation_tokens'] and cert['passed']:
                released=True;release_cert=cert
                entry=self.blocked.pop(sample['action'])
                ev=dict(kind='release',round=t+1,action=sample['action'],incident=entry['incident'],
                    generation=self.generation,window_id=self._window_id,distinct_tokens=len(self.buffer),certificate=cert)
                self.release_events.append(ev);self.events.append(ev);self._close(t,'passed',cert)
            elif self.window_attempts>=self.recovery['max_validation_queries']:
                self._close(t,'inconclusive_or_lower_bound_failed',cert)
        elif sample['action'] not in self.blocked:
            self.anchor.setdefault(sample['action'],{}).setdefault(sample['token'],sample)
        # Evidence-triggered new retry generation; keep every GP observation.
        # Use the received pilot mean relative to the detector's previous center,
        # not a true channel name or evaluator's change flag.
        center=event.get('detector_center');link=sample.get('telemetry')
        improving=bool(event.get('alarm') and center is not None and link is not None
                       and float(link[0])-float(center[0])>=self.recovery['cqi_improvement_db'])
        if improving:
            self._close(t,'new_observed_improvement_generation')
            self.generation+=1;self.anchor={}
            self.events.append(dict(kind='observed_cqi_improvement',round=t+1,generation=self.generation,
                pilot_evidence_token=sample.get('pilot_evidence_token'),delta_db=float(link[0])-float(center[0])))
        after=self.operational_snapshot(raw)
        self.observation_meta=dict(quarantine_count_after=len(self.blocked),quarantined_keys_after=sorted(self.blocked),
            quarantined_after_observation=sample['action'] in self.blocked,released_after_observation=released,
            release_certificate=release_cert,validation_distinct_tokens_after=len(self.buffer),
            revalidation_generation_after=self.generation,cqi_improvement_event=improving,
            raw_gp_incumbent_after=raw['keys'][raw['incumbent']] if raw['incumbent'] is not None else None)
        return mean,bad,event,fresh,after

    def proposal(self):
        raw=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=False,beta=3.8)
        # Same final beta and direct GP/guard eligibility, with the observed-failure veto.
        safe=raw['gp_safe'].copy()
        for key in self.guard['keys']:safe[raw['keys'].index(key)]=True
        safe &= np.array([k not in self.blocked for k in raw['keys']])
        ids=np.flatnonzero(safe)
        if not len(ids):return dict(action=None,r=None,beta=3.8,reason='no_unquarantined_final_candidate')
        ix=int(min(ids,key=lambda i:(raw['rates'][i],raw['mean'][i,2],raw['keys'][i])))
        return dict(action=raw['keys'][ix],r=float(raw['rates'][ix]),beta=3.8)
