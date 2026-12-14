from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v907_endpoint import audit_pair, freeze_comparison, shortlist, validate_candidates


def proposal(c):
    return dict(action=f"c{c}_quality",r=c/96)


class FakeView:
    def __init__(self):
        self.ids = [f"id{i}" for i in range(3750)]
        self.roles = dict(confirm=list(range(1000)), tune=list(range(1000,2500)), audit=list(range(2500,3750)))
        self.pair = ["paired"]
        self.audit_reads = 0
        self.backend = self
        self.draws = []
        self.audits = []

    def measure(self, context, key, role, indices, tag, meta):
        assert role == "endpoint_validation" and meta["policy_input"] is False
        assert not (set(indices)&set(self.roles["audit"]))
        assert tag[-2] == "v907 endpoint validation"
        self.draws.append((key, tag[-1]))
        n = len(indices)
        acc = .80 if key == "c24_quality" else .83
        correct = np.r_[np.arange(1000)<int(acc*1000),np.arange(1500)<int(acc*1500)]
        values = np.c_[np.full(n,34.),correct]
        return dict(ids=tuple(self.ids[i] for i in indices),values=values,latency=20.,latency_sem=.1,
                    token=str((key,tag[-1])),randomness_seed=tag[-1])

    def audit(self, context, key, thresholds):
        self.audit_reads += 1
        self.audits.append(key)
        return dict(passed=key!="c24_quality",beta=3.2,n=1250)


class EndpointTests(unittest.TestCase):
    thresholds = [31.,.79,100.]
    options = dict(draws=3,radius_c=8,candidates=6,validation_beta=3.2)

    def test_revalidates_in_rate_order_with_distinct_images_and_no_audit(self):
        view = FakeView()
        candidates = [dict(action=f"c{c}_quality",c=c) for c in (24,25,26)]
        validation = validate_candidates(candidates,self.thresholds,0,view,
            {"endpoint_comparison":self.options,"method":"no_reset","scenario":"stationary_awgn","replicate":0},
            "awgn10",lambda:False)
        self.assertEqual(view.audit_reads,0)
        self.assertEqual(view.draws,[(f"c{c}_quality",d) for c in (24,25) for d in range(3)])
        self.assertEqual(validation["selected"]["action"],"c25_quality")
        self.assertEqual(validation["checks"][1]["certificate"]["n"],2500)
        self.assertEqual(validation["checks"][1]["certificate"]["beta"],3.2)

    def test_shortlist_excludes_unobserved_blocked_and_guard(self):
        from unittest.mock import patch
        names = ["c22_quality","c23_quality","c24_quality","c25_quality","c26_quality","c48_quality"]
        panels = {key:{"A":dict(values=np.array([[33.,.84]]))} for key in names if key!="c22_quality"}
        c = SimpleNamespace(gp=None,store=None,thresholds=self.thresholds,n=1000,guard={},
            candidate={},panels=panels,blocked={"c23_quality"},_qualified=lambda k:k=="c25_quality",
            center_key="c25_quality")
        snapshot = dict(keys=names, rates=np.array([22,23,24,25,26,48])/96,
                        gp_safe=np.array([True,True,True,False,False,True]))
        with patch("v907_endpoint.bounds",return_value=snapshot):
            got = shortlist(c,self.options)
        self.assertEqual([r["action"] for r in got],["c24_quality","c25_quality"])

    def test_failed_new_audit_does_not_use_passing_baseline_as_fallback(self):
        view = FakeView()
        base, new = audit_pair(view,"awgn10",self.thresholds,proposal(30),{"selected":proposal(24)})
        self.assertEqual(base["status"],"certified_lower_r")
        self.assertEqual(new["recommendation"]["status"],"abstain_audit_failed")
        self.assertEqual(view.audits,["c30_quality","c24_quality"])
        self.assertIsNone(new["recommendation"]["r"])

    def test_shared_action_uses_one_audit_and_a_higher_pick_cannot_replace_original(self):
        view = FakeView()
        baseline, improved = audit_pair(view,"awgn10",self.thresholds,proposal(30),{"selected":proposal(31)})
        self.assertTrue(improved["shared_audit"])
        self.assertEqual(view.audits,["c30_quality"])
        self.assertEqual(baseline,improved["recommendation"])
        self.assertEqual(freeze_comparison(proposal(30),{"selected":None})[0],proposal(30))


if __name__ == "__main__":
    unittest.main()
