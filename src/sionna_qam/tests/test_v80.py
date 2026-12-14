import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v80_common import candidates,schedules,validate_schedule,changes,immutable,gp_profile
from v80_bank import SyntheticRawBank,BankView
from v80_policy import Controller,bounds
from v80_trace import run_trace
from v80_detector import EvidenceDetector
from v80_study import ranking
from v76_io import read


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=SyntheticRawBank();cls.bank=BankView(cls.raw,20.)
        cls.candidate=next(c for c in candidates('smoke') if c['prior']=='cold' and c['acquisition']=='frontier')
    def make_job(self,role='dev_fit',method='declared_reset',watchdog=2,schedule=None):
        return dict(candidate=self.candidate,thresholds=[35.,.75,100.],
            schedule=schedule or [(6,'awgn20'),(10,'rayleigh20')],scenario='unit',snr=20.,
            role=role,seed=23,replicate=0,watchdog=watchdog,pilot_n=16,method=method,
            phase_budget=10,record_snapshots=True)
    def make_controller(self,watchdog=2):
        guard=self.bank.guard([35.,.75,100.])
        controller=Controller(self.bank.actions,self.bank.prior('awgn20','cold'),self.candidate,
            [35.,.75,100.],750,guard,'no_reset',watchdog,10)
        seed=[self.bank.get('awgn20',k,t,0,'dev_fit',16) for k in guard['keys'] for t in (-3,-2,-1)]
        controller.seed(seed)
        return controller
    def test_research_candidates_are_thirty(self):
        cc=candidates();self.assertEqual(len(cc),30)
        self.assertEqual(len({c['name'] for c in cc}),30)
    def test_all_schedules_constant_nominal_snr(self):
        for _,schedule in schedules(15.):validate_schedule(schedule,15.)
        with self.assertRaisesRegex(ValueError,'SNR change'):validate_schedule([(5,'awgn20'),(5,'rayleigh15')],20.)
    def test_missing_rayleigh15_does_not_substitute20(self):
        with self.assertRaisesRegex(ValueError,'Missing measured contexts'):BankView(self.raw,15.)
    def test_disjoint_development_and_audit(self):
        a=set(self.bank.roles['dev_fit']);b=set(self.bank.roles['dev_check']);c=set(self.bank.roles['audit'])
        self.assertEqual(len(a),750);self.assertFalse(a&b or a&c or b&c)
    def test_bad_role_partition_rejected(self):
        raw=SyntheticRawBank();raw.roles['tune'][0]=raw.roles['audit'][0]
        with self.assertRaisesRegex(ValueError,'partition'):BankView(raw,20.)
    def test_policy_cannot_request_audit_observation(self):
        with self.assertRaisesRegex(ValueError,'cannot read'):self.bank.get('awgn20','c48_quality',0,0,'audit',16)
    def test_decision_api_has_no_current_environment(self):
        self.assertEqual(list(inspect.signature(Controller.decide).parameters),['self','t'])
    def test_equal_past_different_future_identical_prefix(self):
        a=run_trace(self.bank,self.make_job(schedule=[(8,'awgn20'),(8,'rayleigh20')]))
        b=run_trace(self.bank,self.make_job(schedule=[(16,'awgn20')]))
        aa=[(r['action'],r['incumbent_r'],r['reason']) for r in a['rows'][:8]]
        bb=[(r['action'],r['incumbent_r'],r['reason']) for r in b['rows'][:8]]
        self.assertEqual(aa,bb)
    def test_declared_reset_applies_next_round(self):
        result=run_trace(self.bank,self.make_job())
        self.assertEqual(result['summary']['resets'],[8])
        self.assertFalse(result['rows'][6]['reset_before_action'])
        self.assertTrue(result['rows'][6]['reset_next_round'])
        self.assertTrue(result['rows'][7]['reset_before_action'])
    def test_no_reset_keeps_history(self):
        result=run_trace(self.bank,self.make_job(method='no_reset'))
        self.assertEqual(result['summary']['resets'],[])
        self.assertFalse(any(r['reset_before_action'] for r in result['rows']))
    def test_watchdog_two_forced_transmissions(self):
        controller=self.make_controller(2)
        sample=self.bank.get('awgn20','c48_quality',11,0,'dev_fit',16)
        bad=copy.deepcopy(sample);bad['values'][:,0]=10.;bad['token']='unit-bad'
        controller.observe(bad,0)
        for t in (1,2):
            key,reason,_=controller.decide(t)
            self.assertEqual((key,reason),('c48_quality','violation_watchdog'))
            controller.observe(sample,t)
        self.assertNotEqual(controller.decide(3)[1],'violation_watchdog')
    def test_watchdog_zero_does_not_insert_guard_timer(self):
        controller=self.make_controller(0)
        sample=copy.deepcopy(self.bank.get('awgn20','c48_quality',11,0,'dev_fit',16))
        sample['values'][:,0]=10.;sample['token']='unit-bad-zero'
        controller.observe(sample,0)
        self.assertNotEqual(controller.decide(1)[1],'violation_watchdog')
    def test_duplicate_gp_panel_does_not_reduce_variance(self):
        controller=self.make_controller()
        sample=self.bank.get('awgn20','c48_quality',11,0,'dev_fit',16)
        controller.store.add(sample);variance=controller.gp.posterior(controller.store)[1].copy()
        self.assertFalse(controller.store.add(sample))
        np.testing.assert_array_equal(variance,controller.gp.posterior(controller.store)[1])
    def test_full_cqi_identity_independent_of_action(self):
        a=self.bank.get('awgn20','c48_quality',1,0,'dev_fit',0)
        b=self.bank.get('awgn20','c12_slim',1,0,'dev_fit',0)
        self.assertEqual(a['pilot_evidence_token'],b['pilot_evidence_token'])
        self.assertNotEqual(a['token'],b['token'])
    def test_partial_cqi_identity_is_not_full_panel_token(self):
        seen={};found=False
        for t in range(12):
            s=self.bank.get('awgn20','c48_quality',t,0,'dev_fit',16)
            if s['token'] in seen:
                self.assertNotEqual(s['pilot_evidence_token'],seen[s['token']]);found=True;break
            seen[s['token']]=s['pilot_evidence_token']
        self.assertTrue(found)
    def test_detector_duplicate_evidence_not_accumulated(self):
        config=dict(threshold=3.,allowance=1.5,rebase_window=3,cooldown=5)
        detector=EvidenceDetector(config,self.bank.pilot_features())
        seed=[self.bank.get('awgn20','c48_quality',t,0,'dev_fit',0) for t in (-3,-2,-1)]
        detector.initialize(seed);sample=seed[0]
        for t in range(25):
            event=detector.update(sample,t)
            self.assertFalse(event['alarm']);self.assertFalse(event['new_pilot_evidence'])
        self.assertEqual(detector.base.g,0.)
    def test_detector_rebase_can_finish_with_three_draws(self):
        config=dict(threshold=3.,allowance=1.5,rebase_window=3,cooldown=5)
        detector=EvidenceDetector(config,self.bank.pilot_features())
        detector.initialize([self.bank.get('awgn20','c48_quality',t,0,'dev_fit',0) for t in (-3,-2,-1)])
        event=detector.update(self.bank.get('rayleigh20','c48_quality',0,0,'dev_fit',0),0)
        self.assertTrue(event['alarm'])
        for t in range(1,30):detector.update(self.bank.get('rayleigh20','c48_quality',t,0,'dev_fit',0),t)
        self.assertFalse(detector.base.rebasing)
        event=detector.update(self.bank.get('awgn20','c48_quality',40,0,'dev_fit',0),40)
        self.assertTrue(event['alarm'])
    def test_development_never_reads_final_audit(self):
        before=self.bank.audit_reads
        run_trace(self.bank,self.make_job())
        self.assertEqual(self.bank.audit_reads,before)
    def test_final_failed_audit_is_one_shot_abstention(self):
        bank=BankView(self.raw,20.);orig=bank.audit
        def reject(*args):
            result=orig(*args);result['passed']=False;return result
        bank.audit=reject
        result=run_trace(bank,self.make_job(role='confirm'))
        self.assertEqual(bank.audit_reads,1)
        self.assertEqual(result['summary']['recommendation_status'],'abstain_audit_failed')
        self.assertIsNone(result['summary']['recommended_r'])
        self.assertFalse(result['summary']['recommendation']['alternative_candidate_after_audit'])
    def test_guard_infeasible_stops_without_query_or_audit(self):
        job=self.make_job(role='confirm');job['thresholds']=[55.,.99,100.]
        before=self.bank.audit_reads;result=run_trace(self.bank,job)
        self.assertEqual(result['summary']['status'],'guard_infeasible')
        self.assertEqual(result['rows'],[]);self.assertEqual(self.bank.audit_reads,before)
    def test_every_queried_action_is_conditionally_safe(self):
        for candidate in candidates('smoke'):
            job=self.make_job();job['candidate']=candidate
            trace=run_trace(self.bank,job)
            self.assertTrue(all(r['selected_conditional_safe'] for r in trace['rows']))
    def test_snapshot_expanders_are_post_update(self):
        trace=run_trace(self.bank,self.make_job())
        self.assertTrue(trace['snapshots'])
        self.assertTrue(all('after this observation' in s['snapshot_scope'] for s in trace['snapshots']))
    def test_protocol_resumes_tuple_schedule_as_json_lists(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'protocol.json';immutable(p,dict(schedule=[(6,'awgn20')]))
            immutable(p,dict(schedule=[[6,'awgn20']]))
            with self.assertRaisesRegex(ValueError,'Protocol changed'):immutable(p,dict(schedule=[(7,'awgn20')]))
    def test_risk_ranking_does_not_reward_unsafe_low_rate(self):
        base=dict(status='completed',rounds=100,later_violations=0,violations=0,
                  mean_query_r=.4,phases=[dict(stable_last_window=True)])
        bad=dict(base,later_violations=20,violations=20,mean_query_r=.1)
        self.assertLess(ranking([base],.01)['score'],ranking([bad],.01)['score'])


class LipschitzTests(unittest.TestCase):
    def fixture(self):
        keys=['c6_quality','c7_quality','c8_quality','c7_slim']
        actions=[dict(key=k,c=int(k.split('_')[0][1:]),mode=k.split('_')[1]) for k in keys]
        lower=np.array([-1.,-.5,2.,-.5]);upper=np.array([1.,2.5,3.,2.5])
        lo=np.c_[35+.5*lower,.75+.02*lower,100-.3*upper]
        hi=np.c_[35+.5*upper,.75+.02*upper,100-.3*lower]
        safe=np.array([False,False,True,False]);rates=np.array([a['c']/96 for a in actions])
        snap=dict(keys=keys,mean=(lo+hi)/2,lower=lo,upper=hi,safe=safe,gp_safe=safe.copy(),rates=rates)
        gp=type('FakeGP',(),dict(actions=actions,keys=keys))()
        return gp,snap
    def test_lipschitz_closure_and_expander_without_cross_mode_transfer(self):
        gp,snap=self.fixture()
        with patch('v80_policy.snapshot',return_value=snap):
            result=bounds(gp,None,[35,.75,100],750,dict(key='c8_quality',keys=['c8_quality'],passed=True),
                          dict(acquisition='lipschitz',lipschitz=105.))
        self.assertEqual(result['safe'].tolist(),[False,True,True,False])
        self.assertTrue(result['expanders'][1]);self.assertFalse(result['expanders'][0])
        self.assertEqual(result['incumbent'],1)
    def test_larger_regularizer_does_not_expand_farther(self):
        gp,snap=self.fixture()
        with patch('v80_policy.snapshot',return_value=snap):
            result=bounds(gp,None,[35,.75,100],750,dict(key='c8_quality',keys=['c8_quality'],passed=True),
                          dict(acquisition='lipschitz',lipschitz=300.))
        self.assertEqual(result['safe'].tolist(),[False,False,True,False])


if __name__=='__main__':unittest.main()
