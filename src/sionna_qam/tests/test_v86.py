"""Regressions for the stale-GP low-R -> max-R -> same low-R failure loop."""
import collections
import inspect
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v86_stability import StableController,config
from v85_recovery import NoEligibleAction


class StaleGP:
    def __init__(self,method='no_reset'):
        self.method=method;self.thresholds=[35,.78,100];self.watchdog_budget=2;self.watchdog=0
        self.guard=dict(key='c48_quality',keys=['c48_quality'],passed=True)
        self.gp=object();self.store=types.SimpleNamespace(rows=[]);self.pending=False;self.resets=[]
        self.decision_meta={};self.exploration_attempts=0;self.arm_attempts=collections.Counter()
        self.exploration=dict(utility_cost_weight=.12);self.candidate={};self.n=32;self.seen=set()
        n=3;mean=np.tile([37,.9,10.],(n,1));var=np.ones((n,3))
        self.snap=dict(keys=['c16_quality','c20_quality','c48_quality'],rates=np.array([16,20,48])/96,
            incumbent=0,safe=np.ones(n,bool),gp_safe=np.ones(n,bool),mean=mean,var=var,
            cov=np.stack([np.eye(n)]*3),population_floor=np.array([.05,.01,.02]),
            lower=mean-np.array([1,.04,1]),upper=mean+np.array([1,.04,1]),
            gain=np.ones(n,int),expanders=np.ones(n,bool),minimizers=np.array([True,False,False]))
    def decide(self,t):
        self.last_reset_applied=False
        if self.watchdog:self.watchdog-=1;return 'c48_quality','violation_watchdog',self.snap
        self.last_reason='exploit_event_hold'
        return 'c16_quality',self.last_reason,self.snap
    def observe(self,s,t,declared_change=False):
        mean=np.r_[s['values'].mean(0),s['latency']];p,a,d=self.thresholds
        bad=[bool(mean[0]<p),bool(mean[1]<a),bool(mean[2]>d)]
        if any(bad):self.watchdog=self.watchdog_budget
        fresh=s['token'] not in self.seen
        if fresh:self.seen.add(s['token']);self.store.rows.append(s)
        event=s.get('event',dict(alarm=False))
        if self.method=='detected_reset' and event['alarm']:self.pending=True
        return mean,bad,event,fresh,self.snap


def sample(key,token,p=37.,event=None):
    return dict(action=key,ids=tuple(range(32)),values=np.tile([p,1.],(32,1)),
        latency=10.,latency_sem=.02,token=token,event=event or dict(alarm=False),
        telemetry=np.array([20.,1.]),pilot_evidence_token='pilot:'+token)


def local_anchor(c):
    for j in range(2):c.observe(sample('c20_quality',f'known20:{j}'),j)


class StabilityTests(unittest.TestCase):
    def test_failure_rolls_back_to_verified_local_R_without_two_max_R_rounds(self):
        b=StaleGP();c=StableController(b);local_anchor(c)
        key,_,_=c.decide(2);self.assertEqual(key,'c16_quality')
        c.observe(sample(key,'bad16',34.),2)
        key,reason,_=c.decide(3)
        self.assertEqual(key,'c20_quality');self.assertEqual(reason,'rollback_verified_local')
        self.assertEqual(b.watchdog,0);self.assertEqual(b.watchdog_budget,0)

    def test_same_failed_R_never_reappears_on_a_timer(self):
        b=StaleGP();c=StableController(b);local_anchor(c);original_gp=b.gp;original_store=b.store
        key,_,_=c.decide(2);c.observe(sample(key,'bad16',34.),2)
        for t in range(3,501):
            key,reason,_=c.decide(t)
            self.assertEqual(key,'c20_quality');self.assertNotEqual(reason,'violation_watchdog')
            c.observe(sample(key,f'good20:{t%3}'),t)
        self.assertIs(b.gp,original_gp);self.assertIs(b.store,original_store);self.assertEqual(b.resets,[])

    def test_no_local_certificate_uses_explicit_guard(self):
        c=StableController(StaleGP());key,reason,_=c.decide(0)
        self.assertEqual((key,reason),('c48_quality','guard_no_local_certificate'))
        self.assertEqual(c.decision_meta['max_R_reason'],reason)

    def test_one_good_panel_does_not_certify_operational_incumbent(self):
        b=StaleGP();c=StableController(b);c.observe(sample('c20_quality','one'),0)
        op=c.operational_snapshot(b.snap);self.assertEqual(op['keys'][op['incumbent']],'c48_quality')

    def test_two_distinct_panels_are_required(self):
        b=StaleGP();c=StableController(b)
        for t in (0,1):c.observe(sample('c20_quality','same'),t)
        self.assertFalse(c._qualified('c20_quality'))
        c.observe(sample('c20_quality','different'),2);self.assertTrue(c._qualified('c20_quality'))

    def test_mean_pass_does_not_override_failed_lower_bound(self):
        b=StaleGP();c=StableController(b)
        for j in (0,1):
            s=sample('c20_quality',str(j));s['values'][:,0]=np.tile([34.,36.02],16)
            c.observe(s,j)
        self.assertFalse(c._qualified('c20_quality'))
        self.assertEqual(c.decide(2)[0],'c48_quality')

    def test_current_local_failure_revokes_certificate(self):
        c=StableController(StaleGP());local_anchor(c)
        c.observe(sample('c20_quality','now-fails',34.),2)
        self.assertIn('c20_quality',c.blocked);self.assertFalse(c._qualified('c20_quality'))
        self.assertEqual(c.decide(3)[0],'c48_quality')

    def test_stale_GP_cannot_reject_current_physically_certified_anchor(self):
        b=StaleGP();c=StableController(b);local_anchor(c);b.snap['safe'][1]=False
        c._ban('c16_quality',1,'past_failure')
        self.assertEqual(c.decide(2)[0],'c20_quality')
        self.assertEqual(c.decision_meta['selected_safety_source'],'current_empirical_dynamic_safe_seed')

    def test_failing_guard_causes_abstention(self):
        c=StableController(StaleGP());c.observe(sample('c48_quality','guard-fail',34),0)
        with self.assertRaises(NoEligibleAction):c.decide(1)

    def test_alarm_expires_local_certificates_without_no_reset_GP_deletion(self):
        b=StaleGP();c=StableController(b);local_anchor(c);gp=b.gp;store=b.store
        c.observe(sample('c20_quality','alarm',event=dict(alarm=True,detector_center=[22.,1.])),2)
        self.assertEqual(c.epoch,1);self.assertFalse(c._qualified('c20_quality'))
        self.assertIs(b.gp,gp);self.assertIs(b.store,store);self.assertFalse(b.pending)
        self.assertEqual(c.decide(3)[0],'c48_quality')

    def test_same_feedback_layer_for_no_reset_and_reset(self):
        for method in ('no_reset','detected_reset'):
            b=StaleGP(method);c=StableController(b);local_anchor(c)
            c.observe(sample('c20_quality','change',event=dict(alarm=True,detector_center=[22.,1.])),2)
            self.assertFalse(c._qualified('c20_quality'));self.assertEqual(b.pending,method=='detected_reset')

    def test_only_observed_improvement_reopens_failed_candidate(self):
        b=StaleGP();c=StableController(b);local_anchor(c)
        key,_,_=c.decide(2);c.observe(sample(key,'bad16',34),2)
        c.observe(sample('c20_quality','degradation',event=dict(alarm=True,detector_center=[23.,1.])),3)
        self.assertFalse(c._may_probe('c16_quality'))
        c.observe(sample('c48_quality','improvement',event=dict(alarm=True,detector_center=[17.,5.])),4)
        self.assertTrue(c._may_probe('c16_quality'))

    def test_failed_revalidation_cannot_repeat_in_same_epoch(self):
        b=StaleGP();c=StableController(b);local_anchor(c)
        key,_,_=c.decide(2);c.observe(sample(key,'bad16',34),2)
        c.observe(sample('c48_quality','better',event=dict(alarm=True,detector_center=[17.,5.])),3)
        local_anchor(c)
        key,reason,_=c.decide(4);self.assertEqual(reason,'rollback_verified_local');c.observe(sample(key,'rollback'),4)
        key,reason,_=c.decide(5)
        self.assertEqual((key,reason),('c16_quality','revalidate_after_observed_improvement'))
        c.observe(sample(key,'bad-retry',34),5)
        for t in range(6,100):self.assertEqual(c.decide(t)[0],'c20_quality')

    def test_successful_retry_requires_current_certificate(self):
        c=StableController(StaleGP());local_anchor(c)
        key,_,_=c.decide(2);c.observe(sample(key,'bad16',34),2)
        c.observe(sample('c48_quality','better',event=dict(alarm=True,detector_center=[17.,5.])),3)
        local_anchor(c)
        key,_,_=c.decide(4);c.observe(sample(key,'rollback'),4)
        for t in (5,6):
            key,_,_=c.decide(t);c.observe(sample(key,f'retry{t}'),t)
        self.assertNotIn('c16_quality',c.blocked);self.assertTrue(c._qualified('c16_quality'))
        self.assertEqual(c.release_events[-1]['certificate']['n'],32)

    def test_revalidation_cannot_bypass_GP_eligibility(self):
        b=StaleGP();c=StableController(b);local_anchor(c)
        c._ban('c16_quality',0,'past_failure');c.epoch=1;c.improvement_epoch=1
        b.snap['safe'][0]=False;self.assertEqual(c.decide(2)[0],'c20_quality')

    def test_finite_evidence_failure_gets_excluded_without_automatic_retry(self):
        b=StaleGP();c=StableController(b);local_anchor(c)
        for t in range(2,8):
            key,_,_=c.decide(t);self.assertEqual(key,'c16_quality')
            c.observe(sample(key,'one-replayed-token'),t)
        self.assertIn('c16_quality',c.blocked);self.assertEqual(c.decide(500)[0],'c20_quality')

    def test_confirmation_never_spends_more_than_fixed_budget(self):
        b=StaleGP();c=StableController(b,dict(config(),max_probe_queries=6));local_anchor(c)
        for t in range(20):
            key,_,_=c.decide(t);c.observe(sample(key,'duplicate'),t)
        self.assertLessEqual(c.probes,6)

    def test_decision_api_has_no_true_context_or_future_change_time(self):
        self.assertEqual(list(inspect.signature(StableController.decide).parameters),['self','t'])

    def test_final_proposal_requires_empirical_and_GP_certificate(self):
        b=StaleGP();c=StableController(b);local_anchor(c)
        with patch('v86_stability.bounds',return_value=b.snap):p=c.proposal()
        self.assertEqual(p['action'],'c20_quality');self.assertEqual(p['empirical_certificate']['n'],32)

    def test_final_current_empirical_seed_can_override_stale_GP_at_stronger_beta(self):
        b=StaleGP();c=StableController(b);local_anchor(c);b.snap['gp_safe'][1]=False
        with patch('v86_stability.bounds',return_value=b.snap):p=c.proposal()
        self.assertEqual(p['action'],'c20_quality');self.assertEqual(p['empirical_certificate']['beta'],3.8)

    def test_new_CLI_has_two_primary_methods_and_one_accuracy_target(self):
        from run_v86 import parser
        a=parser().parse_args([])
        self.assertEqual(a.methods,'no_reset,detected_reset');self.assertEqual(a.accuracies,'.75')

    def test_legacy_diagnostic_exactly_preserves_original_V85_actions(self):
        from v80_bank import BankView,SyntheticRawBank
        from v84_policy import cases
        from v85_trace import run_trace as old_trace
        from v86_trace import run_trace as new_trace
        job=dict(candidate=dict(name='cold',prior='cold',length=.35,explore_fraction=.35,acquisition='frontier',lipschitz=None),
            thresholds=[35,.75,100],role='dev_fit',method='no_reset',watchdog=2,phase_budget=100,pilot_n=16,
            schedule=[(12,'awgn20'),(24,'rayleigh20')],snr=20,seed=0,replicate=0,scenario='unit',record_snapshots=False,
            exploration=next(v for v in cases(.75) if v['name']=='E_event_local'),recovery=None,stability=None)
        left=old_trace(BankView(SyntheticRawBank(),20),job)
        right=new_trace(BankView(SyntheticRawBank(),20),dict(job,method='legacy_no_reset'))
        for a,b in zip(left['rows'],right['rows']):
            for k in ('action','reason','query_r','psnr_db','accuracy','new_gp_evidence','reset_before_action'):
                self.assertEqual(a[k],b[k],k)

    def test_fixed_methods_match_before_any_channel_alarm(self):
        from v80_bank import BankView,SyntheticRawBank
        from v84_policy import cases
        from v86_trace import run_trace
        job=dict(candidate=dict(name='cold',prior='cold',length=.35,explore_fraction=.35,acquisition='frontier',lipschitz=None),
            thresholds=[35,.75,100],role='dev_fit',method='no_reset',watchdog=0,phase_budget=100,pilot_n=16,
            schedule=[(30,'awgn20')],snr=20,seed=0,replicate=0,scenario='unit',record_snapshots=False,
            exploration=next(v for v in cases(.75) if v['name']=='E_event_local'),stability=config())
        lock=dict(selected=[dict(pilot_n=16,qualified=True,config=dict(threshold=14.,allowance=1.5,rebase_window=3,cooldown=5))])
        left=run_trace(BankView(SyntheticRawBank(),20),job,lock)
        right=run_trace(BankView(SyntheticRawBank(),20),dict(job,method='detected_reset'),lock)
        self.assertEqual(left['summary']['alarm_count'],0)
        for a,b in zip(left['rows'],right['rows']):
            for k in ('action','reason','query_r','incumbent','raw_violation'):
                self.assertEqual(a[k],b[k],k)


if __name__=='__main__':unittest.main()
