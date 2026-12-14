import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
from v76_io import read, write
from v89_online import AnalyticBackend, OnlineView, average_samples, qualify_seeds, pilot_packets, seed_for
from v89_study import plan, execute, collect
from v89_detector import PilotCalibrationView, develop
from v89_plot import diagnostics


def arguments(root, **overrides):
    a = dict(output=Path(root), seed=89026, round_images=1000, latency_samples=3,
        batch_size=128, log_every=1000, snrs=[20.], profiles=['P31_A75'],
        scenarios=['stationary_awgn','awgn_to_rayleigh'], runs=1,
        pre_rounds=8,post_rounds=12,return_rounds=8,delay_ms=100.,radius_c=3,
        probe_budget=96,min_information=.05,guard_draws=3,audit_draws=3,
        reference_grid='none',reference_draws=3,detector_runs=1)
    a.update(overrides); return SimpleNamespace(**a)


class FreshOnlineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.args = arguments(self.root)
        self.backend = AnalyticBackend(self.args)
        with contextlib.redirect_stdout(io.StringIO()):
            self.guards = qualify_seeds(self.backend,20.,self.root/'guards.json')
        self.features = PilotCalibrationView(20.,self.args.seed).features
        self.jobs = plan(self.args)
        self.lock = dict(features=self.features,selected=[dict(pilot_n=16,qualified=True,
            config=dict(threshold=112.,allowance=4.,rebase_window=3,cooldown=5,route_confirmations=3,route_confidence=.95))])

    def view(self, job=None):
        return OnlineView(self.backend,20.,job or self.jobs[0],self.guards,self.features)

    def test_new_noise_and_fading_for_each_round_instead_of_modulo_three(self):
        v=self.view();samples=[v.get('rayleigh20','c24_quality',t,0,'confirm') for t in range(8)]
        self.assertEqual(len({s['token'] for s in samples}),8)
        self.assertEqual(len({s['randomness_seed'] for s in samples}),8)
        self.assertFalse(np.array_equal(samples[0]['values'],samples[3]['values']))
        self.assertEqual(samples[0]['ids'],samples[-1]['ids'])

    def test_no_reset_and_reset_receive_paired_randomness(self):
        a=self.view(self.jobs[0]);b=self.view(self.jobs[1])
        x=a.get('awgn20','c24_quality',5,0,'confirm');y=b.get('awgn20','c24_quality',5,0,'confirm')
        self.assertEqual(x['randomness_seed'],y['randomness_seed'])
        np.testing.assert_array_equal(x['values'],y['values'])
        self.assertEqual(x['pilot_evidence_token'],y['pilot_evidence_token'])

    def test_action_does_not_change_the_paired_radio_seed(self):
        a=self.view();x=a.get('rayleigh20','c12_slim',4,0,'confirm');y=a.get('rayleigh20','c48_quality',4,0,'confirm')
        self.assertEqual(x['randomness_seed'],y['randomness_seed'])
        self.assertEqual(x['pilot_evidence_token'],y['pilot_evidence_token'])
        self.assertNotEqual(x['token'],y['token'])

    def test_new_repetition_gets_independent_channel_stream(self):
        a=self.view();j=dict(self.jobs[0],replicate=1);b=self.view(j)
        x=a.get('rayleigh20','c24_quality',4,0,'confirm');y=b.get('rayleigh20','c24_quality',4,0,'confirm')
        self.assertNotEqual(x['randomness_seed'],y['randomness_seed'])

    def test_reference_accessor_cannot_measure_a_hidden_grid(self):
        before=self.backend.ledger.queries
        result=self.view().reference('rayleigh20',[31,.75,100],'confirm')
        self.assertIsNone(result['r_star']);self.assertEqual(before,self.backend.ledger.queries)
        self.assertTrue(all(not x['certified'] for x in result['actions'].values()))

    def test_policy_cannot_query_guard_or_audit_data(self):
        for role in ('guard','audit','prior','dev_check'):
            with self.assertRaises(ValueError):self.view().get('awgn20','c48_quality',0,0,role)

    def test_no_three_draw_capacity_is_left_in_online_adapter(self):
        self.assertGreater(self.view().draws,sum(n for n,c in self.jobs[0]['schedule']))
        self.assertGreater(self.jobs[0]['exploration']['probe_draw_cap'],3)

    def test_guard_is_for_declared_scenario_envelope_only(self):
        guards={ctx:dict(v) for ctx,v in self.guards.items()}
        for sample in guards['rayleigh20'].values():sample['values']=sample['values'].copy();sample['values'][:,0]=-100
        stationary=OnlineView(self.backend,20.,self.jobs[0],guards,self.features)
        shifted=OnlineView(self.backend,20.,next(j for j in self.jobs if j['scenario']=='awgn_to_rayleigh'),guards,self.features)
        self.assertTrue(stationary.guard([31,.75,100])['passed'])
        self.assertFalse(shifted.guard([31,.75,100])['passed'])

    def test_repeated_noise_draws_do_not_multiply_unique_image_count(self):
        v=self.view();samples=[v.get('awgn20','c48_quality',t,0,'confirm') for t in range(4)]
        from lab_data import certificate
        result=certificate(average_samples(samples),[31,.75,100],3.2)
        self.assertEqual(result['n'],1000)

    def test_completed_trace_resume_skips_all_forward_measurements(self):
        job=self.jobs[0]
        with contextlib.redirect_stdout(io.StringIO()):
            first=execute(self.backend,job,self.guards,self.lock,self.root)
            before=self.backend.ledger.queries
            second=execute(self.backend,job,self.guards,self.lock,self.root)
        self.assertEqual(first,second);self.assertEqual(self.backend.ledger.queries,before)
        self.assertTrue(first['all_control_tokens_fresh'])
        self.assertIsNone(first['terminal_stable'])
        self.assertFalse(first['reference_convergence_evaluated'])

    def test_incomplete_trace_replays_same_logical_stream_without_inflating_completed_trace(self):
        count=[0]
        def stop():count[0]+=1;return count[0]>4
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):execute(self.backend,self.jobs[0],self.guards,self.lock,self.root,stop)
            self.assertFalse(list((self.root/'traces').glob('*/summary.json')))
            execute(self.backend,self.jobs[0],self.guards,self.lock,self.root)
        audit=collect(self.root)
        self.assertFalse(audit['errors']);self.assertEqual(audit['traces'],1)

    def test_fresh_trace_audit_checks_no_reset_gp_history(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for job in self.jobs:execute(self.backend,job,self.guards,self.lock,self.root)
        audit=collect(self.root)
        self.assertFalse(audit['errors']);self.assertEqual(audit['traces'],len(self.jobs))
        for p in (self.root/'traces').glob('*/rounds.csv'):
            with p.open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
            self.assertEqual(len({r['randomness_key'] for r in rr}),len(rr))

    def test_changed_channel_snr_is_rejected(self):
        job=dict(self.jobs[0],schedule=[(8,'awgn20'),(12,'rayleigh10')])
        with self.assertRaises(ValueError):execute(self.backend,job,self.guards,self.lock,self.root)

    def test_pilot_physics_is_finite_and_rayleigh_spread_is_larger(self):
        a=pilot_packets(15,'awgn',10000,100);b=pilot_packets(15,'rayleigh',10000,100)
        self.assertTrue(np.isfinite(a).all());self.assertGreater(b.std(),3*a.std())

    def test_guard_resume_preserves_measured_results_without_remeasuring(self):
        before=self.backend.ledger.queries
        with contextlib.redirect_stdout(io.StringIO()):g=qualify_seeds(self.backend,20.,self.root/'guards.json')
        self.assertEqual(before,self.backend.ledger.queries)
        np.testing.assert_array_equal(g['awgn20']['c48_quality']['values'],self.guards['awgn20']['c48_quality']['values'])

    def test_failed_detector_check_is_not_replaced_with_a_second_candidate(self):
        good=dict(qualified=True,missed=0,extra=0,sham_alarms=0,sham_rate=0.,p95_delay=2.)
        bad=dict(good,qualified=False,sham_alarms=1,sham_rate=.01)
        with patch('v89_detector.run_profile',return_value=[]),patch('v89_detector.score',side_effect=[good]*24+[bad]):
            with contextlib.redirect_stdout(io.StringIO()):lock=develop(20.,self.args,self.root/'lock.json')
        self.assertFalse(lock['selected'][0]['qualified'])
        self.assertFalse(lock['protocol']['confirmation_used'])

    def test_untouched_slimmable_and_safety_files_are_byte_identical(self):
        hashes=read(HOME/'reference_inputs/v89_frozen_core_sha256.json')
        changed={'lab_gp.py','lab_data.py','v80_policy.py','v85_recovery.py'}
        for name,expected in hashes.items():
            if name not in changed:self.assertEqual(hashlib.sha256((HOME/name).read_bytes()).hexdigest(),expected,name)

    def test_diagnostics_excludes_weights_and_contains_final_status(self):
        import zipfile
        write(dict(status='completed'),self.root/'run_status.json')
        (self.root/'weights.pt').write_bytes(b'not real weights');(self.root/'data.npz').write_bytes(b'not data')
        archive=diagnostics(self.root)
        with zipfile.ZipFile(archive) as z:
            self.assertIsNone(z.testzip());self.assertNotIn('weights.pt',z.namelist());self.assertNotIn('data.npz',z.namelist())
            self.assertEqual(json.loads(z.read('run_status.json'))['status'],'completed')


if __name__=='__main__':unittest.main()
