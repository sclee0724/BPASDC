"""Original control streams; separately tagged fresh terminal confirmations."""
from v90_online import OnlineView as OriginalView
from v901_online import NeuralBackend,AnalyticBackend,qualify_seeds


class OnlineView(OriginalView):
    def completion_get(self,context,key,index):
        tag=self.pair+['terminal_completion',int(index)]
        sample=self.backend.measure(context,key,'confirm',self.roles['confirm'],tag,
            meta=dict(method=self.job['method'],scenario=self.job['scenario'],replicate=self.job['replicate'],
                finisher=self.job['finisher'],purpose='terminal_local_confirmation',completion_index=index+1,
                control_round=False,uses_audit_images=False))
        sample.pop('cqi',None);sample['telemetry']=None
        return sample
