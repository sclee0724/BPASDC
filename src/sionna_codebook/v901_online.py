"""Steady-state timing: untimed hardware initialization is separately charged.

No QoS observation is discarded. Warmups use a dummy image, never enter the
GP/certificates, and cannot consume or change a logical channel-query seed.
"""
import time
from v90_online import AnalyticBackend, qualify_seeds, average_samples
from v90_online import NeuralBackend as PreviousNeuralBackend
from v89_online import seed_for
from v80_common import channel_context
from lab_data import digest


class TimingWarmup:
    def _ensure_timing_ready(self, context, key):
        if not hasattr(self,'_timing_ready'): self._timing_ready=set()
        config=(context,key,self.args.precision)
        if config not in self._timing_ready:
            self._hardware_warmup(context,key)
            self._timing_ready.add(config)


class NeuralBackend(TimingWarmup,PreviousNeuralBackend):
    def _hardware_warmup(self,context,key):
        torch=self.torch;core=self.core;channel,snr=channel_context(context)
        c=int(key.split('_')[0][1:]);mode=key.split('_')[1]
        steps=self.args.timing_warmups;begin=time.monotonic()
        tag=['v901 untimed hardware warmup',context,key,self.args.precision]
        seed=seed_for(tag)
        with torch.inference_mode(),self.model.budget(mode):
            x=torch.zeros(1,3,32,32,device=core.DEVICE)
            noise,h,pn=core.radio_draws(1,48,core.DEVICE,seed,self.model.pilot_symbols)
            for _ in range(steps):
                with core.v5_amp(self.cfg):
                    image=self.model(x,c,snr,channel,noise[:,:32*c].contiguous(),h,pn).float()
            # The classifier is not part of the processing-latency target, but
            # initializing it here also keeps first-use work outside the QoS panel.
            with torch.autocast(core.DEVICE.type,enabled=False):self.classifier(image.float())
            if core.DEVICE.type=='cuda':torch.cuda.synchronize()
        elapsed=time.monotonic()-begin
        self.ledger.record(dict(source_kind=self.kind,context=context,action=key,role='hardware_warmup',
            purpose='untimed_hardware_warmup_NOT_GP_EVIDENCE',images=steps,model_forward_calls=steps,
            classifier_forward_calls=1,dummy_image=True,unique_source_images=0,
            randomness_seed=seed,randomness_key=digest(tag),logical_tag=tag,
            wall_seconds=elapsed,processing_ms=None,policy_input=False))
        print('V901_HARDWARE_WARMUP',dict(context=context,action=key,steps=steps,wall_seconds=elapsed,
            policy_observation=False),flush=True)

    def measure(self,context,key,role,indices,tag,meta=None):
        self._ensure_timing_ready(context,key)
        sample=super().measure(context,key,role,indices,tag,meta)
        sample['latency_protocol']='steady-state after separately recorded untimed configuration warmup'
        return sample
