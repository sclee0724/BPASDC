from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_data import certificate
from lab_gp import snapshot
from v80_policy import bounds
from v90_control import KnownShiftController
from v906_experiment import operating_jobs


def sample(token):
    n = 1000
    return dict(ids=list(range(n)), values=np.c_[np.full(n, 33.), np.arange(n) < 825],
                latency=20., latency_sem=.1, token=token)


class AccBetaTests(unittest.TestCase):
    def setUp(self):
        self.th = [31., .79, 100.]
        self.mean = np.array([[35., .827, 22.], [34., .842, 20.]])
        self.var = np.array([[.2, .00016, .03], [.2, .00016, .03]])
        self.gp = SimpleNamespace(keys=['c20_quality','c21_quality'],
                                  actions=[dict(c=20),dict(c=21)],profile={'acquisition':'frontier'},
                                  posterior=lambda store: (self.mean,self.var,np.array([np.diag(v) for v in self.var.T])))

    def test_acc_only_gp_can_admit_an_action_and_strict_terminal_is_unaffected(self):
        baseline = snapshot(self.gp,None,self.th,3.2,1000,None,False)
        experimental = snapshot(self.gp,None,self.th,3.2,1000,None,False,accuracy_beta=2.8)
        self.assertFalse(baseline['safe'][0])
        self.assertTrue(experimental['safe'][0])
        for field in ('lower','upper'):
            np.testing.assert_array_equal(experimental[field][:,[0,2]],baseline[field][:,[0,2]])
        guard = dict(key=None,passed=False,keys=[])
        with_setting = bounds(self.gp,None,self.th,1000,guard,
                              dict(acquisition='frontier',operating_accuracy_beta=2.8),beta=3.8)
        strict = snapshot(self.gp,None,self.th,3.8,1000,None,False)
        np.testing.assert_array_equal(with_setting['lower'],strict['lower'])

    def test_operating_and_terminal_physical_certificates_use_same_images(self):
        one = sample('a')
        base = SimpleNamespace(candidate={'operating_accuracy_beta':2.8}, thresholds=self.th)
        controller = object.__new__(KnownShiftController)
        controller.base = base
        controller.stability = {'beta':3.2,'operating_accuracy_beta':2.8}
        controller.panels = {'c20_quality': {'a':one, 'b':sample('b')}}
        controller.certificates = {'c20_quality':controller._operating_certificate(controller.panels['c20_quality'])}
        relaxed = controller.certificates['c20_quality']
        self.assertTrue(relaxed['passed'])
        controller.restore_terminal_bounds()
        strict = controller.certificates['c20_quality']
        self.assertEqual(strict,certificate(one,self.th,3.2))
        self.assertFalse(strict['passed'])
        self.assertEqual((strict['n'],relaxed['n']),(1000,1000))
        self.assertEqual(strict['lower'][0],relaxed['lower'][0])
        self.assertEqual(strict['latency_upper'],relaxed['latency_upper'])
        self.assertNotIn('operating_accuracy_beta',base.candidate)

    def test_operating_knobs_do_not_touch_the_default_or_each_other(self):
        job = dict(candidate={},stability={})
        operating_jobs([job],SimpleNamespace(acc_gp_beta=3.2,acc_confirm_beta=3.2))
        self.assertEqual(job,dict(candidate={},stability={}))
        operating_jobs([job],SimpleNamespace(acc_gp_beta=2.8,acc_confirm_beta=3.2))
        self.assertEqual(job,dict(candidate={'operating_accuracy_beta':2.8},stability={}))


if __name__ == '__main__':
    unittest.main()
