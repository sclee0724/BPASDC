"""CPU random networks: engineering checks, not CIFAR research evidence."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HOME=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HOME))


class NeuralDecompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from v76_io import bootstrap_legacy
        bootstrap_legacy()
        import bpasdc_v6_engine as core
        from v76_model import SemanticSlimmableJSCC
        torch.set_num_threads(1);torch.manual_seed(905);core.DEVICE=torch.device('cpu')
        cfg,_=core.server_config(core.server_parser().parse_args(['--profile','debug']))
        cfg.decoder_width=64;cfg.amp=False
        model=SemanticSlimmableJSCC(cfg,24,2,16,16).eval();classifier=core.Classifier(True).eval()
        class Ledger:
            def __init__(self):self.records=[]
            def record(self,v):self.records.append(v)
        cls.backend=SimpleNamespace(torch=torch,core=core,model=model,classifier=classifier,cfg=cfg,
            args=SimpleNamespace(batch_size=2),x=torch.rand(4,3,32,32),y=torch.tensor([0,1,2,3]),
            ids=['smoke0','smoke1','smoke2','smoke3'],ledger=Ledger(),kind='RANDOM_CPU_ENGINEERING_ONLY')

    def test_real_slimmable_decomposition_matches_original_forward(self):
        from v905_diagnostics import infer
        b=self.backend;before=b.core.model_digest(b.model);class_before=b.core.model_digest(b.classifier)
        mode=b.model.decoder_mode;semantic=b.model.semantic_enabled
        for ctx in ('awgn20','rayleigh15'):
            for md in ('quality','balanced','slim'):
                out,exe=infer(b,ctx,8,md,[0,1],521,check_forward=True)
                self.assertLessEqual(float(out['production_forward_max_error']),2e-5)
                self.assertEqual(out['psnr'].shape,(2,));self.assertFalse(exe['dense_then_mask'])
        self.assertEqual(before,b.core.model_digest(b.model));self.assertEqual(class_before,b.core.model_digest(b.classifier))
        self.assertEqual(mode,b.model.decoder_mode);self.assertEqual(semantic,b.model.semantic_enabled)

    def test_oracle_equals_pilot_receiver_when_pilots_are_perfect(self):
        from v905_diagnostics import oracle_receive
        b=self.backend;t=b.torch;c=b.core
        z=t.rand(2,8,8,8);noise,h,pn=c.radio_draws(2,48,c.DEVICE,342,16)
        for channel in ('awgn','rayleigh'):
            actual,snr,_=c.receive_with_pilots(z,15.,channel,16,noise[:,:256],h,t.zeros_like(pn))
            oracle,osnr=oracle_receive(c,z,15.,channel,noise[:,:256],h)
            t.testing.assert_close(actual,oracle);t.testing.assert_close(snr,osnr)

    def test_probe_subset_uses_identical_full_panel_radio_draws(self):
        from v905_diagnostics import infer
        b=self.backend
        full,_=infer(b,'rayleigh15',8,'quality',[0,1,2,3],431)
        subset,_=infer(b,'rayleigh15',8,'quality',[0,1],431,draw_population=4)
        np.testing.assert_array_equal(full['psnr'][:2],subset['psnr'])
        np.testing.assert_array_equal(full['pilot_error'][:2],subset['pilot_error'])

    def test_ablations_restore_flags_including_when_forward_raises(self):
        from v905_diagnostics import infer
        from unittest.mock import patch
        b=self.backend;before=b.model.semantic_enabled;mode=b.model.decoder_mode
        for variant in ('noiseless','oracle_csi','semantic_off'):
            out,_=infer(b,'rayleigh15',9,'balanced',[0,1],532,variant)
            self.assertTrue(np.isfinite(out['psnr']).all());self.assertEqual(b.model.semantic_enabled,before)
            self.assertEqual(b.model.decoder_mode,mode)
        with patch.object(b.model,'decode',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):infer(b,'awgn15',9,'slim',[0,1],532,'semantic_off')
        self.assertEqual(b.model.semantic_enabled,before);self.assertEqual(b.model.decoder_mode,mode)
        self.assertEqual(len(b.model.latent_head._forward_hooks),0)


if __name__=='__main__':unittest.main()
