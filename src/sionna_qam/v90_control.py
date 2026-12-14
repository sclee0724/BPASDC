"""Known channel-change notification; no automatic change detector.

Both methods renew physical certificates at the declaration. Only reset clears
the GP/history. The notification contains no channel response or future QoS.
"""
import numpy as np
from v87_local import LocalController, bounds_now
from v85_recovery import panel_certificate


class KnownShiftController(LocalController):
    def __init__(self, base, method, stability):
        if method not in ('no_reset','reset') or base.detector is not None:
            raise ValueError('Known-shift comparison has no automatic detector')
        super().__init__(base, stability)
        self.method = method
        self.declarations = []

    def _operating_certificate(self, panels):
        return panel_certificate(panels,self.thresholds,self.stability['beta'],
            accuracy_beta=self.stability.get('operating_accuracy_beta'),
            psnr_beta=self.stability.get('operating_psnr_beta'))

    def restore_terminal_bounds(self):
        """Remove experimental operating margins before original terminal selection."""
        fields = {'operating_accuracy_beta','operating_psnr_beta'}
        if fields.intersection(self.base.candidate):
            self.base.candidate = {k:v for k,v in self.base.candidate.items() if k not in fields}
        if fields.intersection(self.stability):
            self.stability = {k:v for k,v in self.stability.items() if k not in fields}
            self.certificates = {key: self._operating_certificate(panels)
                                 for key,panels in self.panels.items()}

    def observe(self, sample, t, declared_change=False):
        # Same GP posterior update and measured-QoS computation. The base
        # receives no oracle channel label, schedule, or pre-action warning.
        mean,bad,unused,fresh,raw = self.base.observe(sample,t,False)
        self.base.watchdog = 0
        key=sample['action'];c=int(key.split('_')[0][1:]);released=False;release_cert=None
        if any(bad):
            self._end(t,'measured_QoS_failure');self._ban(key,t,'measured_QoS_failure',sample['token'])
            self.failed_last=key
            if c<48:self.cursor_c=c
            if self.center_key==key:self.center_key=None
            self.recover_up=True
        else:
            panels=self.panels.setdefault(key,{})
            panels.setdefault(sample['token'],sample)
            cert=self._operating_certificate(panels)
            self.certificates[key]=cert
            if self._is_validation and len(panels)>=self.stability['min_panels'] and cert['passed']:
                if key in self.blocked:
                    self.blocked.pop(key);released=True;release_cert=cert
                    ev=dict(kind='release',round=t+1,action=key,epoch=self.epoch,
                        distinct_tokens=len(panels),certificate=cert)
                    self.release_events.append(ev);self.events.append(ev)
                self._end(t,'empirical_certificate_passed')
            elif self._is_validation and (self.active_queries>=self.stability['max_window_queries'] or self.probes>=self.stability['max_probe_queries']):
                self._end(t,'finite_evidence_insufficient');self._ban(key,t,'finite_evidence_insufficient')
            if self._qualified(key) and c<48:
                self.center_key=key;self.cursor_c=c;self.recover_up=False
        if declared_change:
            # A past-channel certificate/failure is not a current-channel
            # certificate/failure. Apply the SAME renewal to both methods.
            self._end(t,'known_channel_change_declared')
            self.epoch+=1;self.panels={};self.certificates={};self.blocked={};self.tried=set()
            self.active=None;self.active_queries=0;self._window_id=None;self.probes=0
            self.improvement_epoch=-1;self.failed_last=None;self.center_key=None
            if c<48:self.cursor_c=c
            self.recover_up=any(bad)
            if any(bad):
                self._ban(key,t,'first_changed_channel_QoS_failure',sample['token'])
            else:
                self.panels[key]={sample['token']:sample}
                self.certificates[key]=self._operating_certificate(self.panels[key])
            if self.method=='reset':self.base.pending=True
            ev=dict(kind='known_channel_change_declared',round=t+1,epoch=self.epoch,
                GP_reset_requested=self.method=='reset',current_action=key,
                current_sample_retained_for_physical_certificate=not any(bad),
                no_reset_cursor_retained=self.method=='no_reset')
            self.events.append(ev);self.declarations.append(t+1)
        self.rollback_pending=False
        after=self.operational_snapshot(bounds_now(self))
        self.observation_meta=dict(safety_epoch_after=self.epoch,
            quarantine_count_after=len(self.blocked),quarantined_keys_after=sorted(self.blocked),
            quarantined_after_observation=key in self.blocked,released_after_observation=released,
            release_certificate=release_cert,certificate_expiry_event=bool(declared_change),
            confirmations_distinct_tokens=len(self.panels.get(key,{})),
            no_reset_GP_history_retained=self.method=='no_reset',watchdog_timer_remaining=0,
            local_cursor_c_after=float(self.cursor_c),GP_store_observations=len(self.base.store.rows),
            GP_store_version=self.base.store.version,channel_change_declared_after_action=bool(declared_change),
            declaration_forced_no_reset_seed=False,automatic_change_detector_used=False)
        event=dict(declared_change=bool(declared_change),reset_requested=bool(declared_change and self.method=='reset'))
        return mean,bad,event,fresh,after
