"""Threshold comparisons share random streams, not observations or GP state."""
from v904_online import OnlineView as OriginalView


class OnlineView(OriginalView):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # All thresholds see the same physical randomness at a given round.
        # R/mode/method/finisher are also excluded, as in V904. Decisions remain
        # independent; no QoS result, posterior, or final audit is shared.
        self.pair=['v905-paired-thresholds',self.backend.args.seed,self.job['snr'],
                   self.job['scenario'],self.job['replicate']]
