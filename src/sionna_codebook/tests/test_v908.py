import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab_data import certificate
from v908_audit_report import BETAS, THRESHOLDS, rescore, score_trace


def sample(mean=.8216, psnr=34., latency=15.):
    n=1250
    return dict(values=np.c_[np.full(n,psnr),np.arange(n)<round(mean*n)],latency=latency,latency_sem=.1)


class AuditBetaTests(unittest.TestCase):
    def test_rescore_matches_direct_metric_specific_calculation(self):
        panel = sample()
        original = certificate(panel,THRESHOLDS,3.2)
        for beta in BETAS:
            record = rescore(original,beta)
            direct = certificate(panel,THRESHOLDS,3.2,accuracy_beta=beta)
            self.assertAlmostEqual(record["audit_acc_lower"],direct["lower"][1],places=14)
            self.assertEqual(record["audit_psnr_lower"],original["lower"][0])
            self.assertEqual(record["audit_latency_upper_ms"],original["latency_upper"])
            self.assertEqual(record["audit_pass"],direct["passed"])
        self.assertEqual(rescore(original,3.2)["audit_acc_lower"],original["lower"][1])

    def test_relaxation_never_admits_psnr_or_latency_failure(self):
        for panel in (sample(psnr=30),sample(latency=101)):
            cert = certificate(panel,THRESHOLDS,3.2)
            for beta in BETAS:
                self.assertFalse(rescore(cert,beta)["audit_pass"])
            self.assertTrue(rescore(cert,2.4)["acc_pass"])

    def test_candidate_rate_and_evidence_id_are_fixed_when_status_changes(self):
        proposal = dict(action="c24_balanced",r=.25)
        cert = certificate(sample(),THRESHOLDS,3.2)
        audit = dict(action=None,r=None,status="abstain_audit_failed",audit_accessed=True,
                     audit_queries=1,alternative_candidate_after_audit=False,certificate=cert)
        trace = dict(trace_id="fixture",snr=10,scenario="stationary_awgn",method="no_reset",
                     replicate=0,status="completed",rounds=160,violations=0,thresholds=THRESHOLDS,
                     proposal=proposal,recommendation=audit,
                     paired_endpoint=dict(both_candidates_locked_before_audit=True,
                         no_retry_after_audit=True,proposal=proposal,recommendation=audit,
                         selection_reason="fixed_fixture"))
        rows = score_trace(trace)
        self.assertEqual({r["frozen_R"] for r in rows},{.25})
        self.assertEqual({r["audit_evidence_id"] for r in rows},{"fixture/c24_balanced"})
        self.assertEqual({r["recommended_R"] for r in rows if r["acc_beta"]==3.2},{None})
        self.assertEqual({r["recommended_R"] for r in rows if r["acc_beta"]==2.8},{.25})
        self.assertTrue(all(r["audit_image_count"]==1250 for r in rows))

    def test_start_failure_is_separate_from_an_audit_failure(self):
        trace = dict(trace_id="fixture",snr=10,scenario="awgn_to_rayleigh",method="no_reset",
                     replicate=0,status="guard_infeasible",rounds=0,violations=None,thresholds=THRESHOLDS,
                     proposal=dict(action=None,r=None),recommendation={"status":"not_started"})
        rows = score_trace(trace)
        self.assertTrue(all(r["outcome"]=="not_audited" and r["recommended_R"] is None for r in rows))
        self.assertTrue(all(not r["audited"] for r in rows))

    def test_original_audit_evidence_must_be_valid(self):
        original = certificate(sample(),THRESHOLDS,3.2)
        with self.assertRaises(ValueError):
            rescore(dict(original,n=2500),2.8)
        with self.assertRaises(ValueError):
            rescore(dict(original,passed=True),2.8)


if __name__ == "__main__":
    unittest.main()
