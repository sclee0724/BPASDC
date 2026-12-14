"""Observe each cached pilot panel once per regime, using exact CQI subset IDs."""
from v79_detector import PilotDetector


class EvidenceDetector:
    def __init__(self,config,features):
        self.base=PilotDetector(**config,calibration_features=features)
        self.seen=set();self.last_result=None
    def initialize(self,samples):
        self.base.initialize(samples)
        self.seen={s['pilot_evidence_token'] for s in samples}
    def update(self,sample,round_index):
        token=sample['pilot_evidence_token']
        if token in self.seen:
            return dict(alarm=False,cusum=self.base.g,pilot_z=0.,
                        detector_state='duplicate_pilot_evidence_skipped',new_pilot_evidence=False,
                        alarm_source=None)
        self.seen.add(token)
        result=self.base.update(sample,round_index=round_index)
        result['new_pilot_evidence']=True
        if result['alarm']:
            # Include the triggering observation in the new regime's rebase.
            # Otherwise a 3-draw bank offers only two unseen panels afterwards.
            self.base.pending=[self.base.observation(sample)]
            self.seen={token}
        self.last_result=result
        return result
