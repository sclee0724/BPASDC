"""Causal local recovery; a received CQI alarm must not force no-reset to .5."""
import collections
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v87_local import LocalController,config,bounds_now as real_bounds_now
from v85_recovery import NoEligibleAction


class Base:
    def __init__(self,method='no_reset'):
        self.method=method;self.thresholds=[35,.8,100];self.watchdog_budget=0;self.watchdog=0
        self.guard=dict(key='c48_quality',keys=['c48_quality'],passed=True)
        self.gp=object();self.store=types.SimpleNamespace(rows=[],version=0);self.pending=False;self.resets=[]
        self.decision_meta={};self.exploration_attempts=0;self.arm_attempts=collections.Counter()
        self.exploration=dict(utility_cost_weight=.12);self.candidate={};self.n=32;self.seen=set();self.last_reset_applied=False
        cs=[16,17,18,20,48];n=len(cs);mean=np.tile([37,.9,10.],(n,1));var=np.ones((n,3))
        self.snap=dict(keys=[f'c{c}_quality' for c in cs],rates=np.array(cs)/96,
            incumbent=0,safe=np.ones(n,bool),gp_safe=np.ones(n,bool),mean=mean,var=var,
            cov=np.stack([np.eye(n)]*3),population_floor=np.array([.05,.01,.02]),
            lower=mean-np.array([1,.04,1]),upper=mean+np.array([1,.04,1]),
            gain=np.ones(n,int),expanders=np.ones(n,bool),minimizers=np.array([True,False,False,False,False]))
    def decide(self,t):
        self.last_reset_applied=False;self.last_reason='exploit_event_hold'
        return 'c16_quality',self.last_reason,self.snap
    def observe(self,s,t,declared_change=False):
        mean=np.r_[s['values'].mean(0),s['latency']];p,a,d=self.thresholds
        bad=[bool(mean[0]<p),bool(mean[1]<a),bool(mean[2]>d)]
        fresh=s['token'] not in self.seen
        if fresh:self.seen.add(s['token']);self.store.rows.append(s);self.store.version+=1
        event=s.get('event',dict(alarm=False))
        if self.method=='detected_reset' and event['alarm']:self.pending=True
        return mean,bad,event,fresh,self.snap


def sample(key,token,p=37,event=None):
    return dict(action=key,ids=tuple(range(32)),values=np.tile([p,1.],(32,1)),
        latency=10.,latency_sem=.02,token=token,event=event or dict(alarm=False),
        telemetry=np.array([20.,1.]),pilot_evidence_token='pilot:'+token)


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.patcher=patch('v87_local.bounds_now',lambda c:c.base.snap if hasattr(c.base,'snap') else real_bounds_now(c));self.patcher.start();self.addCleanup(self.patcher.stop)

    def make(self):
        b=Base();c=LocalController(b);c.started=True;c.cursor_c=16
        return c,b

    def test_no_reset_alarm_retains_GP_store_and_local_cursor(self):
        c,b=self.make();gp=b.gp;store=b.store
        c.observe(sample('c16_quality','alarm',event=dict(alarm=True,detector_center=[23.,1.])),60)
        key,reason,_=c.decide(61)
        self.assertEqual(key,'c16_quality');self.assertNotEqual(reason,'guard_no_admissible_nonmax_candidate')
        self.assertIs(b.gp,gp);self.assertIs(b.store,store);self.assertFalse(b.pending)
        self.assertEqual(c.cursor_c,16);self.assertEqual(c.certificates,{})

    def test_failed_current_R_selects_nearby_larger_safe_candidate(self):
        c,b=self.make();c.observe(sample('c16_quality','failure16',34),60)
        key,reason,_=c.decide(61);self.assertEqual(key,'c17_quality')
        self.assertEqual(reason,'confirm_local_safe_candidate');self.assertEqual(c.decision_meta['query_distance_c'],1)

    def test_recovery_can_advance_without_maximum_R_bounce(self):
        c,b=self.make()
        for t,key in [(60,'c16_quality'),(61,'c17_quality')]:
            c.observe(sample(key,f'bad{t}',34),t)
            chosen,_,_=c.decide(t+1)
            self.assertNotEqual(chosen,'c48_quality')
        self.assertEqual(chosen,'c18_quality')

    def test_nearest_nonmax_is_used_when_small_radius_has_no_safe_point(self):
        c,b=self.make();b.snap['safe'][:3]=False
        key,_,_=c.decide(1)
        self.assertEqual(key,'c20_quality');self.assertTrue(c.decision_meta['local_radius_widened'])

    def test_guard_only_when_no_admissible_nonmax_candidate(self):
        c,b=self.make();b.snap['safe'][:-1]=False
        key,reason,_=c.decide(1)
        self.assertEqual(key,'c48_quality');self.assertEqual(reason,'guard_no_admissible_nonmax_candidate')
        self.assertEqual(c.decision_meta['admissible_nonmax_count'],0)

    def test_guard_fallback_property_over_GP_masks_and_failure_masks(self):
        for safe_bits in range(16):
            for blocked_bits in range(16):
                c,b=self.make()
                for i in range(4):
                    b.snap['safe'][i]=bool(safe_bits&(1<<i))
                    if blocked_bits&(1<<i):c._ban(b.snap['keys'][i],0,'past_failure')
                expected=any(b.snap['safe'][i] and b.snap['keys'][i] not in c.blocked for i in range(4))
                key,_,_=c.decide(1)
                self.assertEqual(key!='c48_quality',expected,(safe_bits,blocked_bits,key))

    def test_failed_key_is_not_normal_operation_after_alarm(self):
        c,b=self.make();c.observe(sample('c16_quality','bad',34,event=dict(alarm=True,detector_center=[23.,1.])),1)
        for t in range(2,10):
            key,_,_=c.decide(t);self.assertNotEqual(key,'c16_quality');c.observe(sample(key,f'pass{t}'),t)

    def test_old_empirical_certificates_are_not_assumed_valid_after_alarm(self):
        c,b=self.make()
        for t in (0,1):c.observe(sample('c16_quality',f'known{t}'),t)
        self.assertTrue(c._qualified('c16_quality'))
        c.observe(sample('c16_quality','alarm',event=dict(alarm=True,detector_center=[23.,1.])),2)
        self.assertFalse(c._qualified('c16_quality'));self.assertEqual(c.cursor_c,16)

    def test_unknown_GP_unsafe_neighbor_is_not_selected_to_draw_a_smooth_curve(self):
        c,b=self.make();b.snap['safe'][0]=False;b.snap['safe'][1]=False
        key,_,_=c.decide(1);self.assertEqual(key,'c18_quality')

    def test_current_empirical_seed_survives_stale_GP_rejection(self):
        c,b=self.make()
        for t in (0,1):c.observe(sample('c16_quality',f'known{t}'),t)
        b.snap['safe'][:-1]=False
        key,_,_=c.decide(2);self.assertEqual(key,'c16_quality')
        self.assertEqual(c.decision_meta['selected_safety_source'],'current_empirical_dynamic_safe_seed')

    def test_same_failed_R_cannot_repeat_on_a_timer(self):
        c,b=self.make();c.observe(sample('c16_quality','bad',34),1)
        for t in range(2,161):
            key,_,_=c.decide(t);self.assertNotEqual(key,'c16_quality');c.observe(sample(key,f'known:{t%3}'),t)
        self.assertEqual(b.resets,[])

    def test_duplicate_panels_do_not_promote_local_candidate(self):
        c,b=self.make()
        for t in range(6):
            key,_,_=c.decide(t);c.observe(sample(key,'one-panel'),t)
        self.assertFalse(c._qualified('c16_quality'));self.assertIn('c16_quality',c.blocked)

    def test_guard_initialization_is_labelled_separately(self):
        c=LocalController(Base());key,reason,_=c.decide(0)
        self.assertEqual((key,reason),('c48_quality','initial_safe_seed'))
        self.assertTrue(c.decision_meta['initialization_action'])

    def test_guard_can_fail_and_abstain_instead_of_claiming_safety(self):
        c,b=self.make();b.snap['safe'][:-1]=False;c._ban('c48_quality',0,'failure')
        with self.assertRaises(NoEligibleAction):c.decide(1)

    def test_budget_exhaustion_is_not_reported_as_no_safe_candidate(self):
        c,b=self.make();c.probes=c.stability['max_probe_queries']
        with self.assertRaisesRegex(NoEligibleAction,'budget'):c.decide(1)

    def test_CLI_prespecifies_78_79_80_and_two_methods(self):
        from run_v87 import parser
        a=parser().parse_args([])
        self.assertEqual(a.accuracies,'.78,.79,.80');self.assertEqual(a.methods,'no_reset,detected_reset')
        self.assertEqual(a.gpu,'0');self.assertEqual(a.radius_c,3)

    def test_active_confirmation_can_use_current_empirical_evidence_if_old_GP_rejects_it(self):
        c,b=self.make();key,_,_=c.decide(0);c.observe(sample(key,'one'),0)
        b.snap['safe'][0]=False
        key,_,_=c.decide(1);self.assertEqual(key,'c16_quality')
        self.assertTrue(c.decision_meta['selected_current_empirical_certificate'])
        self.assertEqual(c.decision_meta['selected_current_empirical_panels'],1)
        c.observe(sample(key,'two'),1);self.assertTrue(c._qualified(key))

    def test_only_observed_improvement_can_reopen_failed_action(self):
        c,b=self.make();c.observe(sample('c16_quality','bad',34),0)
        c.observe(sample('c17_quality','improve',event=dict(alarm=True,detector_center=[17.,1.])),1)
        released=False
        for t in range(2,10):
            key,_,_=c.decide(t);c.observe(sample(key,f'pass{t}'),t)
            if key=='c16_quality' and key not in c.blocked:released=True;break
        self.assertTrue(released);self.assertEqual(len(c.release_events),1)

    def test_real_EventController_no_reset_retains_GP_while_reset_restarts_after_alarm(self):
        from v80_bank import BankView,SyntheticRawBank
        from v84_policy import cases
        from v87_trace import run_trace
        job=dict(candidate=dict(name='cold',prior='cold',length=.35,explore_fraction=.35,acquisition='frontier',lipschitz=None),
            thresholds=[35,.78,100],role='dev_fit',method='no_reset',watchdog=0,phase_budget=100,pilot_n=16,
            schedule=[(12,'awgn20'),(48,'rayleigh20')],snr=20,seed=0,replicate=0,scenario='unit',record_snapshots=False,
            exploration=next(v for v in cases(.78) if v['name']=='E_event_local'),stability=config())
        lock=dict(selected=[dict(pilot_n=16,qualified=True,config=dict(threshold=14.,allowance=1.5,rebase_window=3,cooldown=5))])
        traces={m:run_trace(BankView(SyntheticRawBank(),20),dict(job,method=m),lock) for m in ('no_reset','detected_reset')}
        self.assertEqual(traces['no_reset']['summary']['resets'],[])
        self.assertGreater(traces['no_reset']['summary']['alarm_count'],0)
        self.assertGreater(len(traces['detected_reset']['summary']['resets']),0)
        for trace in traces.values():
            for row in trace['rows']:
                if row['query_r']==.5 and not row['initialization_action'] and not row['reset_reanchor_action']:
                    self.assertEqual(row['admissible_nonmax_count'],0)


if __name__=='__main__':unittest.main()
