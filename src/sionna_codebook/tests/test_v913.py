from types import SimpleNamespace
import unittest

from lab_bank import roles_for_ids
from v913_guard import extension_indices
from v913_protocol import BASELINE, BETAS, SNRS, THRESHOLDS, build_jobs, compare_beta_cases


class CommonQoSTests(unittest.TestCase):
    def test_fixed_targets_and_distinct_channel_streams_by_stage(self):
        args=SimpleNamespace(
            snrs=SNRS, seed=913020, development_runs=2, runs=3,
            dev_pre_rounds=40, dev_post_rounds=80, pre_rounds=60, post_rounds=100, return_rounds=60,
            radius_c=3, probe_budget=96, min_information=.05, completion_radius_c=6, completion_per_arm=4,
        )
        dev=build_jobs(args,"development",BETAS)
        val=build_jobs(args,"confirmation",(BASELINE,"P24_A24"))
        self.assertEqual((len(dev),len(val)),(144,108))
        self.assertEqual(sum(sum(n for n,_ in j["schedule"]) for j in dev+val),36720)
        self.assertEqual({tuple(j["thresholds"]) for j in dev+val},{THRESHOLDS})
        self.assertFalse({j["seed"] for j in dev} & {j["seed"] for j in val})
        self.assertTrue(all(not j["record_snapshots"] for j in dev))

    def test_guard_expansion_preserves_independent_image_roles(self):
        roles=roles_for_ids(list(range(5000)))
        extension=extension_indices(roles)
        self.assertEqual(len(extension),2000)
        self.assertFalse(set(extension)&set(roles["audit"]))
        self.assertFalse(set(extension)&set(roles["confirm"]))
        roles["prior"][0]=roles["audit"][0]
        with self.assertRaisesRegex(ValueError,"disjoint"):
            extension_indices(roles)

    def test_small_rate_cannot_override_added_violations(self):
        base=dict(snr=10, scenario="awgn_to_rayleigh", method="no_reset", replicate=0,
            beta_case=BASELINE, completed=True, started=True, tail_R=.3, raw_violations=2,
            psnr_violations=1, accuracy_violations=1, latency_violations=0, post_shift_violations=2)
        risky=dict(base,beta_case="P24_A24",tail_R=.20,psnr_violations=2,accuracy_violations=0)
        alternative=dict(base,beta_case="P32_A24",tail_R=.27)
        choice,records=compare_beta_cases([risky, base, alternative])
        self.assertEqual(choice["beta_case"],"P32_A24")
        self.assertFalse(next(r for r in records if r["beta_case"]==risky["beta_case"])["eligible"])


if __name__ == "__main__":
    unittest.main()
