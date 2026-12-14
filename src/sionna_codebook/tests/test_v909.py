from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab_data import certificate
from lab_gp import snapshot
from v90_control import KnownShiftController
from v908_audit_report import rescore, THRESHOLDS
from v909_matrix import matrix_jobs,parse_betas
from v909_report import compare_candidates


class MetricBetaTests(unittest.TestCase):
    def test_psnr_only_gp_relaxation_leaves_accuracy_and_latency_bounds(self):
        means=np.array([[31.28,.85,20.],[33.,.84,20.]])
        variance=np.array([[.01,.00016,.2],[.01,.00016,.2]])
        covariance=np.array([np.diag(v) for v in variance.T])
        gp=SimpleNamespace(keys=["c14_quality","c16_quality"],actions=[dict(c=14),dict(c=16)],
                           profile={"acquisition":"frontier"},posterior=lambda s:(means,variance,covariance))
        original=snapshot(gp,None,THRESHOLDS,3.2,1000,None,False,accuracy_beta=2.8)
        revised=snapshot(gp,None,THRESHOLDS,3.2,1000,None,False,accuracy_beta=2.8,psnr_beta=2.4)
        self.assertFalse(original["safe"][0])
        self.assertTrue(revised["safe"][0])
        for key in ("lower","upper"):
            np.testing.assert_array_equal(original[key][:,1:],revised[key][:,1:])

    def test_audit_metric_sweep_is_same_evidence_and_matches_direct_bounds(self):
        n=1250
        panel=dict(values=np.c_[np.linspace(26.,37.,n),np.arange(n)<1030],latency=20.,latency_sem=.02)
        base=certificate(panel,THRESHOLDS,3.2)
        for p in (3.2,2.8,2.4):
            for a in (3.2,2.8,2.4):
                calculated=rescore(base,a,psnr_beta=p)
                direct=certificate(panel,THRESHOLDS,3.2,accuracy_beta=a,psnr_beta=p)
                self.assertAlmostEqual(calculated["audit_psnr_lower"],direct["lower"][0],places=13)
                self.assertAlmostEqual(calculated["audit_acc_lower"],direct["lower"][1],places=13)
                self.assertEqual(calculated["audit_latency_upper_ms"],base["latency_upper"])
                self.assertEqual(calculated["audit_pass"],direct["passed"])

    def test_restore_both_metric_multipliers_before_terminal_selection(self):
        active={"operating_accuracy_beta":2.8,"operating_psnr_beta":2.4}
        c=object.__new__(KnownShiftController)
        c.base=SimpleNamespace(candidate=dict(active),thresholds=THRESHOLDS)
        c.stability=dict(active,beta=3.2)
        n=1000
        sample=dict(ids=range(n),values=np.c_[np.linspace(29.,34.,n),np.arange(n)<830],
                    latency=20.,latency_sem=.01)
        c.panels={"c24_quality":{"one":sample}}
        preview=c._operating_certificate(c.panels["c24_quality"])
        c.restore_terminal_bounds()
        strict=c.certificates["c24_quality"]
        self.assertGreater(preview["lower"][0],strict["lower"][0])
        self.assertGreater(preview["lower"][1],strict["lower"][1])
        self.assertEqual(preview["latency_upper"],strict["latency_upper"])
        self.assertEqual(c.base.candidate,{})
        self.assertEqual(c.stability,{"beta":3.2})

    def test_factorial_plan_keeps_matched_baseline_and_margins(self):
        ps= parse_betas("3.2,2.4")
        ac= parse_betas("3.2,2.8,2.4")
        old=dict(candidate={},stability={},seed=9)
        jobs=matrix_jobs([old],ps,ac)
        self.assertEqual(len(jobs),6)
        base=next(j for j in jobs if j["beta_case"]=="P32_A28")
        self.assertEqual(base["candidate"],{"operating_accuracy_beta":2.8})
        self.assertEqual({j["seed"] for j in jobs},{9})
        self.assertEqual(old,dict(candidate={},stability={},seed=9))

    def test_screen_does_not_hide_lost_pass_or_increased_accuracy_violations(self):
        base=dict(status="completed",lower_R_pass=True,recommended_R=.3,operating_R=.29,
                  control_violations=1,validation_violations=0,control_psnr_violations=1,
                  control_accuracy_violations=0,control_latency_violations=0)
        lowered=dict(base,recommended_R=.26)
        self.assertTrue(compare_candidates({0:lowered},{0:base})["shortlist_for_followup"])
        changed=dict(lowered,control_accuracy_violations=1,control_psnr_violations=0)
        self.assertFalse(compare_candidates({0:changed},{0:base})["shortlist_for_followup"])
        failed=dict(lowered,lower_R_pass=False,recommended_R=None)
        self.assertFalse(compare_candidates({0:failed},{0:base})["shortlist_for_followup"])


if __name__ == "__main__":
    unittest.main()
