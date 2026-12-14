from pathlib import Path
import copy,tempfile,unittest,sys
from types import SimpleNamespace
import numpy as np
HOME=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HOME))
from run_v905 import parser
from v905_config import normalize
from v905_study import plan,configure_profiles
from v905_diagnostics import summarize_stack,prefix_delta,diagnostic_tag,cohorts_for,load_cell,run_diagnostics
from v905_online import OnlineView
from v89_online import AnalyticBackend,seed_for
from v76_io import read,file_sha,write
from lab_bank import atomic_npz


def parsed(extra=()):
    a=parser().parse_args(list(extra));normalize(a);configure_profiles(a)
    a.snrs=[float(s) for s in a.snrs.split(',')];a.profiles=a.profiles.split(',')
    a.scenarios=a.scenarios.split(',');a.finishers=a.finishers.split(',')
    return a


class MatrixTests(unittest.TestCase):
    def test_default_has_all_snrs_and_thresholds_and_historical_anchor(self):
        a=parsed();jobs=plan(a)
        self.assertEqual(a.gpu,'0');self.assertEqual(a.snrs,[20,15,10])
        self.assertEqual(set(a.profiles),{'P31_A75','P31_A78','P31_A80','P35_A78'})
        self.assertEqual(len(jobs),576)
        self.assertEqual(sum(sum(n for n,_ in j['schedule']) for j in jobs),100800)
        self.assertEqual({j['method'] for j in jobs},{'reset','no_reset'})
        for j in jobs:
            self.assertEqual(j['candidate']['length'],.35)
            self.assertEqual(j['candidate']['prior'],'cold')
            self.assertEqual(j['watchdog'],0)

    def test_expanded_thresholds_are_cartesian_and_explicit_profile_overrides(self):
        a=parsed(['--acc-thresholds','75,77,78,79,80','--psnr-thresholds','31,35','--anchor-profiles',''])
        self.assertEqual(len(a.profiles),10)
        self.assertEqual(len(plan(a)),1440)
        b=parsed(['--profiles','P31_A75']);self.assertEqual(len(plan(b)),144)

    def test_invalid_and_audit_diagnostics_are_rejected(self):
        for extra in [['--diagnostic-cohorts','audit'],['--acc-thresholds','80,80'],['--acc-thresholds','nan'],
                      ['--diagnostic-draws','1'],['--probe-cs','8,9','--diagnostic-cs','8']]:
            with self.assertRaises(ValueError):parsed(extra)

    def test_core_source_hashes_stay_exactly_frozen(self):
        for name,sha in read(HOME/'reference_inputs/v909_core_sha256.json').items():
            self.assertEqual(file_sha(HOME/name),sha,name)
        old=HOME.parent/'BPASDC_FinalRecommendation_v904'
        if old.exists():
            for name in ('v90_trace.py','v904_final.py','v76_model.py'):
                self.assertEqual(file_sha(HOME/name),file_sha(old/name),name)

    def test_threshold_noise_pairing_does_not_share_gp_or_qos(self):
        with tempfile.TemporaryDirectory() as td:
            a=parsed();a.output=Path(td);backend=AnalyticBackend(a);jobs=plan(a)
            x=jobs[0];y=next(j for j in jobs if j['profile']=='P31_A80' and j['snr']==x['snr'] and j['method']==x['method'] and j['scenario']==x['scenario'])
            v=OnlineView(backend,x['snr'],x,{})
            w=OnlineView(backend,y['snr'],y,{})
            self.assertEqual(v.pair,w.pair)
            self.assertIsNot(v.query_records,w.query_records)
            self.assertNotEqual(seed_for(v.pair+['confirm',1]),seed_for(v.pair+['confirm',2]))


class DiagnosticTests(unittest.TestCase):
    def test_image_count_is_not_inflated_by_channel_repeats(self):
        correct=np.array([[1,0,1],[1,1,0],[1,0,0],[1,1,1]])
        s=summarize_stack(correct,np.ones_like(correct)*30,np.array([0,1,2]),correct)
        self.assertEqual(s['unique_images'],3);self.assertEqual(s['channel_draws'],4)
        self.assertEqual(s['image_evaluations'],12)
        np.testing.assert_allclose(s['image_correct_probability'],[1,.5,.5])
        np.testing.assert_allclose(s['image_flip_rate'],[0,1,2/3])
        self.assertAlmostEqual(s['unstable_image_fraction'],2/3)

    def test_pairing_prefix_drift_and_tags(self):
        self.assertEqual(diagnostic_tag(1,'rayleigh15','confirm',2),diagnostic_tag(1,'rayleigh15','confirm',2))
        x=np.ones((2,8,2,2));y=np.ones((2,9,2,2));y[:,-1]=20
        a=prefix_delta(x,y);self.assertAlmostEqual(a[0],0);self.assertAlmostEqual(a[2],1)
        y[:,:8]*=2;self.assertAlmostEqual(prefix_delta(x,y)[1],1)

    def test_audit_images_are_prohibited_even_if_role_is_renamed(self):
        b=SimpleNamespace(roles={'confirm':[0,1,2],'audit':[2,3]})
        a=SimpleNamespace(diagnostic_cohorts=['confirm'],round_images=3,diagnostic_images_per_cohort=0)
        with self.assertRaises(ValueError):cohorts_for(b,a)

    def test_resume_rejects_wrong_images_or_seed(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'v.npz';labels=np.array([1,2]);ids=np.array(['a','b'])
            atomic_npz(p,ids=ids,labels=labels,correct=[1,0],psnr=[31,32],prediction=[1,4],margin=[1,-1],fingerprint='sha',seed=3,cell_key='c8_awgn')
            self.assertEqual(load_cell(p,'sha',ids,labels,3)['psnr'].tolist(),[31,32])
            with self.assertRaises(ValueError):load_cell(p,'sha',ids,labels,4)
            with self.assertRaises(ValueError):load_cell(p,'sha',ids[::-1],labels,3)
            with self.assertRaises(ValueError):load_cell(p,'sha',ids,labels,3,'c9_awgn')

    def test_diagnostics_cannot_start_before_all_controls_terminate(self):
        with tempfile.TemporaryDirectory() as td:
            a=SimpleNamespace(output=Path(td))
            with self.assertRaises(ValueError):run_diagnostics(SimpleNamespace(),a)


if __name__=='__main__':unittest.main()
