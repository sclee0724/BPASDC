import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v81_tuning import accuracy_values, influence, rank_rows, select_target, development_grid
from v80_bank import BankView, SyntheticRawBank
from v80_trace import run_trace
from v81_tuning import profiles


def arguments():
    return SimpleNamespace(psnr=35.,delay_ms=100.,accuracies=[.75,.78,.79],baseline_accuracy=.75,
        min_active_fraction=.5,max_extra_channels=8,target_extra_channels=2.,
        development_risk=.01,min_progress_fraction=.8,min_stable_fraction=2/3,min_proxy_fraction=.8)


def summary(c=20,accuracy=.78):
    return dict(status='completed',thresholds=[35.,accuracy,100.],later_violations=0,violations=0,rounds=100,
        phases=[dict(stable_last_window=c<48)],proposal=dict(action=f'c{c}_quality',r=c/96),
        role='dev_fit',schedule=[(100,'awgn20')],trace_id='unit',mean_query_r=c/96)


class AccuracySelectionTests(unittest.TestCase):
    def test_accuracy_fractions_not_percent_or_duplicates(self):
        self.assertEqual(accuracy_values('.79,.75,.785'),[.75,.785,.79])
        for v in ('75,79','.78,.78','0,.8','.8,1','nan,.8'):
            with self.assertRaises(ValueError):accuracy_values(v)

    def test_guard_only_cannot_qualify_as_optimized(self):
        r=summary(48);lookup={('dev_fit','awgn20','c48_quality'):dict(lower=[40.,.84],latency_upper=15.)}
        result=rank_rows([r],lookup,arguments())
        self.assertTrue(result['risk_qualified']);self.assertFalse(result['qualified'])
        self.assertEqual(result['state'],'stagnated_guard')

    def test_mean_accuracy_pass_is_not_certificate_pass(self):
        r=summary(20,.79);lookup={('dev_fit','awgn20','c20_quality'):dict(mean=[36.,.82,15.],lower=[35.5,.78],latency_upper=15.)}
        result=rank_rows([r],lookup,arguments())
        self.assertTrue(result['optimized']);self.assertFalse(result['qualified'])
        self.assertEqual(result['state'],'certificate_proxy_failed')

    def test_high_risk_candidate_rejected_even_with_progress(self):
        r=summary();r['later_violations']=8;r['violations']=8
        lookup={('dev_fit','awgn20','c20_quality'):dict(lower=[36.,.83],latency_upper=15.)}
        self.assertEqual(rank_rows([r],lookup,arguments())['state'],'risk_exceeded')

    def test_unavailable_guard_never_qualifies(self):
        r=summary();r['status']='guard_infeasible'
        result=rank_rows([r],{},arguments());self.assertFalse(result['qualified'])
        self.assertEqual(result['state'],'incomplete_or_guard_infeasible')

    def make_frontiers(self,deltas):
        return [dict(accuracy=.78,role='dev_fit' if i<2 else 'dev_check',context=str(i),feasible=d is not None,
                     extra_c_due_to_accuracy=d) for i,d in enumerate(deltas)]

    def test_nonbinding_accuracy_is_not_selected_as_active(self):
        r=influence(.78,self.make_frontiers([0,0,0,0]),arguments())
        self.assertFalse(r['accuracy_influences_rate'])

    def test_accuracy_must_influence_both_development_folds(self):
        r=influence(.78,self.make_frontiers([2,0,2,0]),arguments())
        self.assertTrue(r['accuracy_influences_rate'])
        self.assertFalse(influence(.78,self.make_frontiers([2,0,0,0]),arguments())['accuracy_influences_rate'])
        self.assertFalse(influence(.78,self.make_frontiers([2,2,0,0]),arguments())['accuracy_influences_rate'])

    def test_excessive_or_infeasible_rate_cost_rejected(self):
        for delta in ([9,9,9,9],[2,None,2,0]):
            self.assertFalse(influence(.78,self.make_frontiers(delta),arguments())['accuracy_influences_rate'])

    def test_failed_search_does_not_silently_relax_target(self):
        candidate=dict(accuracy=.78,qualified=False,accuracy_influences_rate=True)
        result=select_target([candidate],arguments())
        self.assertEqual(result['status'],'no_qualified_target');self.assertIsNone(result['selected'])

    def test_selected_target_must_be_above_baseline_and_influential(self):
        base=dict(qualified=True,accuracy_influences_rate=True,target_extra_distance=0.,
            later_violation_rate=0.,development_proxy_pass_fraction=1.,mean_query_r=.2,
            candidate={'name':'unit'})
        rr=[dict(base,accuracy=.75),dict(base,accuracy=.78),dict(base,accuracy=.79,accuracy_influences_rate=False)]
        self.assertEqual(select_target(rr,arguments())['selected']['accuracy'],.78)


class DevelopmentIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.bank=BankView(SyntheticRawBank(),20.)

    def test_grid_reads_only_development_image_roles(self):
        seen=[];original=self.bank.average
        def tracked(context,key,role):
            seen.append(role)
            if role not in ('dev_fit','dev_check'):raise AssertionError('Selection leakage: '+role)
            return original(context,key,role)
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.bank,'average',side_effect=tracked):
            cells,lookup,frontiers=development_grid(self.bank,arguments(),tmp)
        self.assertEqual(set(seen),{'dev_fit','dev_check'})
        self.assertEqual(len(cells),516);self.assertEqual(self.bank.audit_reads,0)

    def test_accuracy_target_fixed_through_channel_change(self):
        candidate=profiles('smoke')[0]
        job=dict(candidate=candidate,thresholds=[35.,.78,100.],schedule=[(5,'awgn20'),(8,'rayleigh20')],
            scenario='unit',snr=20.,role='dev_fit',seed=1,replicate=0,watchdog=2,pilot_n=16,
            method='declared_reset',phase_budget=8,record_snapshots=True)
        result=run_trace(self.bank,job)
        self.assertEqual(result['summary']['status'],'completed')
        for r in result['rows']:
            self.assertAlmostEqual(r['accuracy_margin_pp'],100*(r['accuracy']-.78))
        self.assertTrue(result['rows'][5]['reset_next_round'])
        self.assertTrue(result['rows'][6]['reset_before_action'])


if __name__=='__main__':unittest.main()
