from pathlib import Path
import sys,tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v901_online import TimingWarmup,NeuralBackend,PreviousNeuralBackend
from v89_online import seed_for
from run_v901 import parser,main


class WarmupTests(unittest.TestCase):
    def test_each_selected_configuration_is_warmed_once(self):
        class Probe(TimingWarmup):
            def __init__(self):self.args=SimpleNamespace(precision='bf16');self.calls=[]
            def _hardware_warmup(self,c,k):self.calls.append((c,k))
        p=Probe();p._ensure_timing_ready('awgn20','c48_quality');p._ensure_timing_ready('awgn20','c48_quality')
        self.assertEqual(p.calls,[('awgn20','c48_quality')])

    def test_channel_rate_mode_and_precision_each_have_separate_initialization(self):
        class Probe(TimingWarmup):
            def __init__(self):self.args=SimpleNamespace(precision='bf16');self.calls=[]
            def _hardware_warmup(self,c,k):self.calls.append((c,k,self.args.precision))
        p=Probe()
        for ctx,key in [('awgn20','c48_quality'),('rayleigh20','c48_quality'),('awgn20','c47_quality'),('awgn20','c48_slim')]:p._ensure_timing_ready(ctx,key)
        p.args.precision='fp32';p._ensure_timing_ready('awgn20','c48_quality')
        self.assertEqual(len(p.calls),5)

    def test_failed_warmup_is_not_marked_ready(self):
        class Probe(TimingWarmup):
            def __init__(self):self.args=SimpleNamespace(precision='bf16');self.n=0
            def _hardware_warmup(self,c,k):
                self.n+=1
                if self.n==1:raise RuntimeError('test hardware failure')
        p=Probe()
        with self.assertRaises(RuntimeError):p._ensure_timing_ready('awgn20','c48_quality')
        p._ensure_timing_ready('awgn20','c48_quality');self.assertEqual(p.n,2)

    def test_warmup_precedes_measurement_and_does_not_enter_returned_qos_panel(self):
        p=NeuralBackend.__new__(NeuralBackend);p.args=SimpleNamespace(precision='bf16')
        events=[];p._hardware_warmup=lambda c,k:events.append('warmup')
        def measured(*args,**kwargs):
            events.append('measure');return dict(ids=tuple(range(1000)),values=np.ones((1000,2)),token='actual-only')
        with patch.object(PreviousNeuralBackend,'measure',side_effect=measured):
            a=p.measure('awgn20','c48_quality','confirm',list(range(1000)),['round',1])
            b=p.measure('awgn20','c48_quality','confirm',list(range(1000)),['round',2])
        self.assertEqual(events,['warmup','measure','measure']);self.assertEqual(len(a['ids']),1000)
        self.assertEqual(a['values'].shape,(1000,2));self.assertEqual(b['token'],'actual-only')

    def test_hardware_rng_does_not_change_logical_query_seed(self):
        tag=['online-confirm',90026,20,'P31_A75','awgn_to_rayleigh',0,'confirm',61]
        before=seed_for(tag);seed_for(['v901 untimed hardware warmup','awgn20','c48_quality','bf16'])
        self.assertEqual(before,seed_for(tag))

    def test_warmup_cannot_be_silently_disabled(self):
        self.assertEqual(parser().parse_args([]).timing_warmups,20)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError,'warmup'):
                main(['--backend','analytic-debug','--timing-warmups','0','--output',root])


if __name__=='__main__':unittest.main()
