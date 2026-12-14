from pathlib import Path
import inspect
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v84_policy import EventController,cases,information_scores
from v83_policy import CaseController
from lab_gp import cold_prior
from v80_bank import BankView,SyntheticRawBank


def setup(letter='D'):
    actions=[dict(key=f'c{c}_quality',c=c,mode='quality') for c in (10,20,48)]
    candidate=dict(name='cold',prior='cold',length=.35,acquisition='frontier',explore_fraction=.35,lipschitz=None)
    cfg=next(c for c in cases(.75) if c['name'].startswith(letter+'_'))
    guard=dict(key='c48_quality',keys=['c48_quality'],passed=True)
    c=EventController(actions,cold_prior(actions),candidate,[35,.75,100],750,guard,'no_reset',2,100,exploration=cfg)
    s=dict(keys=[a['key'] for a in actions],rates=np.array([10,20,48])/96,incumbent=1,
        mean=np.array([[33,.78,10],[36,.83,10],[40,.87,10]]),
        lower=np.array([[30,.7,8],[35.5,.8,8],[39,.84,8]]),upper=np.array([[36,.85,12],[36.5,.86,12],[41,.90,12]]),
        safe=np.array([False,True,True]),gp_safe=np.array([False,True,True]),
        expanders=np.array([False,False,True]),minimizers=np.array([False,True,False]),
        score=np.array([999.,1.,10.]),gain=np.array([0,0,2]),var=np.ones((3,3)),
        cov=np.array([np.eye(3)]*3),population_floor=np.array([.05,.01,.02]))
    s['cov'][:,0,1:]=.7
    return c,s


class EventTests(unittest.TestCase):
    def test_hold_has_no_timer_restart_even_after_thousands_of_rounds(self):
        c,s=setup();c.state='EVIDENCE_PAUSE';c.held_key='c20_quality'
        for t in (60,80,120,160,480,10000):
            with patch('v84_policy.bounds',return_value=s):key,reason,_=c.decide(t)
            self.assertEqual((key,reason),('c20_quality','exploit_event_hold'))
            self.assertFalse(c.decision_meta['gp_resolution_claim'])
            self.assertFalse(c.decision_meta['periodic_review_enabled'])

    def test_zero_information_causes_hold_instead_of_argmax(self):
        c,s=setup();s['cov'][:]=0
        with patch('v84_policy.bounds',return_value=s):key,reason,_=c.decide(0)
        self.assertEqual(key,'c20_quality');self.assertEqual(c.state,'EVIDENCE_PAUSE')
        self.assertEqual(c.block_reason,'marginal_information_below_cost_gate')

    def test_irreducible_floor_is_not_information_gain(self):
        c,s=setup();s['var'][:]=1e-8
        self.assertTrue(np.all(information_scores(s,c.thresholds)==0))

    def test_current_safety_lost_reopens_without_erasing_data(self):
        c,s=setup();c.state='EVIDENCE_PAUSE';c.held_key='c20_quality'
        s['safe'][1]=False;s['gp_safe'][1]=False;s['incumbent']=2
        old=c.store
        with patch('v84_policy.bounds',return_value=s):c.decide(100)
        self.assertIs(c.store,old);self.assertTrue(c.resume_events)
        self.assertEqual(c.resume_events[-1]['reason'],'held_action_lost_safety_certificate')

    def test_declared_change_starts_next_round_not_before_feedback(self):
        c,s=setup();c.method='declared_reset';c.state='EVIDENCE_PAUSE'
        sample=dict(action='c20_quality',ids=tuple(range(4)),values=np.tile([36.,1.],(4,1)),latency=10.,latency_sem=.02,token='first')
        with patch('v80_policy.bounds',return_value=s):c.observe(sample,60,declared_change=True)
        self.assertTrue(c.pending);self.assertFalse(c.last_reset_applied)
        with patch('v84_policy.bounds',return_value=s):_,reason,_=c.decide(61)
        self.assertEqual(reason,'three_round_reanchor');self.assertTrue(c.last_reset_applied)
        self.assertEqual(len(c.store.rows),0)

    def test_alarm_causes_reset_only_for_detected_method(self):
        class Detector:
            def update(self,*a):return dict(alarm=True,new_pilot_evidence=True,cusum=20.,pilot_z=4.,detector_state='alarm')
        for method in ('no_reset','detected_reset'):
            c,s=setup();c.method=method;c.detector=Detector()
            sample=dict(action='c20_quality',ids=(0,1,2,3),values=np.tile([36.,1.],(4,1)),latency=10.,latency_sem=.02,token=method)
            with patch('v80_policy.bounds',return_value=s):c.observe(sample,10)
            self.assertEqual(c.pending,method=='detected_reset')

    def test_single_violation_watchdog_keeps_store(self):
        c,s=setup();c.state='EVIDENCE_PAUSE';c.held_key='c20_quality'
        sample=dict(action='c20_quality',ids=(0,1,2,3),values=np.tile([34.,1.],(4,1)),latency=10.,latency_sem=.02,token='bad')
        old=c.store
        with patch('v80_policy.bounds',return_value=s):c.observe(sample,50)
        self.assertFalse(c.pending);self.assertIs(c.store,old);self.assertEqual(c.watchdog,2)
        with patch('v84_policy.bounds',return_value=s):key,reason,_=c.decide(51)
        self.assertEqual((key,reason),('c48_quality','violation_watchdog'))

    def test_duplicate_bad_feedback_does_not_confirm_two_failures(self):
        c,s=setup();c.state='EVIDENCE_PAUSE'
        sample=dict(action='c20_quality',ids=(0,1,2,3),values=np.tile([34.,1.],(4,1)),latency=10.,latency_sem=.02,token='same')
        with patch('v80_policy.bounds',return_value=s):
            for t in range(5):c.observe(sample,t)
        self.assertEqual(c.bad_streak,1);self.assertEqual(c.state,'EVIDENCE_PAUSE')

    def test_two_distinct_failures_reopen_without_gp_reset(self):
        c,s=setup();c.state='EVIDENCE_PAUSE';old=c.store
        with patch('v80_policy.bounds',return_value=s):
            for t in range(2):
                c.observe(dict(action='c20_quality',ids=(0,1,2,3),values=np.tile([34.,1.],(4,1)),latency=10.,latency_sem=.02,token=str(t)),t)
        self.assertEqual(c.state,'SEARCH');self.assertIs(c.store,old);self.assertFalse(c.pending)

    def test_successful_emergency_guard_does_not_mask_repeated_normal_failures(self):
        c,s=setup();c.state='EVIDENCE_PAUSE'
        with patch('v80_policy.bounds',return_value=s):
            for t,(key,p) in enumerate([('c20_quality',34),('c48_quality',40),('c20_quality',34)]):
                c.observe(dict(action=key,ids=(0,1,2,3),values=np.tile([p,1.],(4,1)),latency=10.,latency_sem=.02,token=str(t)),t)
        self.assertEqual(c.state,'SEARCH')

    def test_local_preference_and_value_qualified_global_fallback(self):
        c,s=setup('E');ix,_=c._pick(s);self.assertEqual(ix,1)
        c.arm_attempts['c20_quality']=6
        ix,_=c._pick(s);self.assertEqual(ix,2);self.assertTrue(c.local_fallback)
        self.assertGreaterEqual(c.last_information,c.exploration['min_information'])

    def test_unsafe_high_score_is_never_queried(self):
        c,s=setup();s['cov'][:,0,0]=100.
        ix,_=c._pick(s);self.assertTrue(s['safe'][ix]);self.assertNotEqual(ix,0)

    def test_exhausted_evidence_stops(self):
        c,s=setup()
        for k in s['keys']:c.arm_attempts[k]=6
        self.assertEqual(c._pick(s),(None,'no_available_unique_information'))

    def test_no_future_or_channel_argument(self):
        self.assertEqual(list(inspect.signature(EventController.decide).parameters),['self','t'])
        self.assertEqual(list(inspect.signature(EventController._pick).parameters),['self','snap'])

    def test_A_B_reproduce_original_V83_actions(self):
        bank=BankView(SyntheticRawBank(),20);guard=bank.guard([35,.75,100])
        candidate=dict(name='cold',prior='cold',length=.35,acquisition='frontier',explore_fraction=.35,lipschitz=None)
        from v83_policy import cases as original_cases
        for letter,original in [('A','A_periodic'),('B','G_combined16')]:
            new=next(c for c in cases(.75) if c['name'][0]==letter)
            old=next(c for c in original_cases(.75) if c['name']==original)
            args=(bank.actions,bank.prior('rayleigh20','cold'),candidate,[35,.75,100],750,guard,'no_reset',2,100,None,3)
            left=CaseController(*args,exploration=new);right=CaseController(*args,exploration=old)
            seeds=[bank.get('rayleigh20',k,t,0,'dev_fit',16) for k in guard['keys'] for t in (-3,-2,-1)]
            left.seed(seeds);right.seed(seeds)
            for t in range(90):
                a=left.decide(t);b=right.decide(t);self.assertEqual(a[:2],b[:2])
                sample=bank.get('rayleigh20',a[0],t,0,'dev_fit',16)
                left.observe(sample,t);right.observe(sample,t)


if __name__=='__main__':unittest.main()
