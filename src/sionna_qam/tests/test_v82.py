import copy
import inspect
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab_gp import cold_prior
from v80_policy import Controller as BaseController
from v80_bank import SyntheticRawBank,BankView
from v80_trace import run_trace
from v82_policy import AdaptiveController,config,optimistic_improvements
from v82_study import score,streams


def snapshot(possible=False):
    keys=['c10_quality','c20_quality','c48_quality'];rates=np.array([10,20,48])/96
    lo=np.array([[30,.70,8],[35.5,.80,8],[40,.84,8]],float)
    hi=np.array([[36 if possible else 34,.85,12],[36.5,.86,12],[41,.90,12]],float)
    return dict(keys=keys,rates=rates,incumbent=1,lower=lo,upper=hi,mean=(lo+hi)/2,
        safe=np.array([False,True,True]),gp_safe=np.array([False,True,True]),
        expanders=np.array([False,False,True]),minimizers=np.array([False,True,False]),
        score=np.array([1.,1.,10.]),gain=np.array([0,0,2]))


def controller(kind='adaptive',possible=False,latch=False):
    s=snapshot(possible);actions=[dict(key=k,c=int(k.split('_')[0][1:]),mode='quality') for k in s['keys']]
    candidate=dict(name='unit',prior='cold',length=.35,acquisition='frontier',explore_fraction=.35,lipschitz=None)
    c=AdaptiveController(actions,cold_prior(actions),candidate,[35,.75,100],750,
        dict(key='c48_quality',keys=['c48_quality'],passed=True),'no_reset',2,100,
        exploration=config('unit',kind,query_budget=2,latch_guard=latch))
    c.stable_key='c20_quality';c.stable_count=24;c.bad_history.extend([False]*16);c.fresh_feedback=8
    # Real Store rows, with duplicate identity and correct shape.
    for key in ('c20_quality','c48_quality'):
        for draw in range(2):
            c.store.add(dict(action=key,ids=tuple(range(4)),values=np.array([[36,1],[36,1],[36,1],[36,0]],float),
                latency=10.,latency_sem=.02,token=key+str(draw)))
    c.exploration_attempts=3
    return c,s


class ResolutionTests(unittest.TestCase):
    def test_optimistic_better_rate_blocks_resolution(self):
        self.assertTrue(optimistic_improvements(snapshot(True),[35,.75,100])[0])
        self.assertFalse(optimistic_improvements(snapshot(False),[35,.75,100]).any())

    def test_either_impossible_constraint_excludes_candidate(self):
        s=snapshot(True);s['upper'][0,1]=.74
        self.assertFalse(optimistic_improvements(s,[35,.75,100]).any())
        s=snapshot(True);s['lower'][0,2]=101
        self.assertFalse(optimistic_improvements(s,[35,.75,100]).any())

    def test_strict_resolution_needs_no_possible_improvement(self):
        c,s=controller('gp_only',False)
        with patch('v82_policy.bounds',return_value=s):key,reason,_=c.decide(40)
        self.assertEqual(c.state,'GP_RESOLVED');self.assertEqual(reason,'exploit_gp_resolved')
        self.assertTrue(c.decision_meta['resolution_gate_ready'])

    def test_budget_pause_is_not_optimality_claim(self):
        c,s=controller('adaptive',True)
        with patch('v82_policy.bounds',return_value=s):c.decide(40)
        self.assertEqual(c.state,'EVIDENCE_PAUSE')
        self.assertFalse(c.decision_meta['gp_resolution_claim'])
        self.assertGreater(c.decision_meta['optimistic_lower_rate_candidates'],0)

    def test_flat_incumbent_alone_does_not_stop(self):
        c,s=controller('adaptive',True);c.fresh_feedback=1
        with patch('v82_policy.bounds',return_value=s):c.decide(40)
        self.assertEqual(c.state,'SEARCH')

    def test_one_draw_cannot_certify_stop(self):
        c,s=controller('adaptive',False);c.store.groups['c20_quality']['count']=1
        with patch('v82_policy.bounds',return_value=s):c.decide(40)
        self.assertEqual(c.state,'SEARCH')

    def test_recent_violation_prevents_pause(self):
        c,s=controller('adaptive',True);c.bad_history.append(True)
        with patch('v82_policy.bounds',return_value=s):c.decide(40)
        self.assertEqual(c.state,'SEARCH')

    def test_guard_stagnation_is_not_convergence(self):
        c,s=controller('adaptive',False);s['incumbent']=2;c.stable_key='c48_quality'
        with patch('v82_policy.bounds',return_value=s):c.decide(40)
        self.assertEqual(c.state,'SEARCH')

    def test_periodic_review_is_sparse_and_not_every_five_rounds(self):
        c,s=controller('adaptive',True)
        with patch('v82_policy.bounds',return_value=s):
            c.decide(40);_,reason,_=c.decide(45)
            self.assertEqual(reason,'exploit_evidence_pause')
            _,reason,_=c.decide(100)
            self.assertTrue(reason.startswith('review_'))

    def test_causal_reset_reopens_and_clears_old_evidence(self):
        c,s=controller('adaptive',True)
        with patch('v82_policy.bounds',return_value=s):
            c.decide(40);c.pending=True;key,reason,_=c.decide(41)
        self.assertEqual(c.state,'SEARCH');self.assertEqual(key,'c48_quality')
        self.assertEqual(reason,'three_round_reanchor');self.assertEqual(c.store.groups,{})
        self.assertFalse(c.hold_guard)

    def test_qos_violation_reopens_without_secret_memory_reset(self):
        c,s=controller('adaptive',True)
        sample=dict(action='c20_quality',ids=tuple(range(4)),values=np.array([[34,1],[34,1],[34,1],[34,0]],float),
            latency=10.,latency_sem=.02,token='new-low-observation')
        with patch('v82_policy.bounds',return_value=s),patch('v80_policy.bounds',return_value=s):
            c.decide(40);c.observe(sample,40)
            self.assertEqual(c.state,'SEARCH');self.assertFalse(c.pending)
            key,reason,_=c.decide(41)
        self.assertEqual(reason,'violation_watchdog');self.assertEqual(key,'c48_quality')
        self.assertIn('new-low-observation',c.store.seen)

    def test_guard_hold_is_guard_only_until_real_reset(self):
        c,s=controller('adaptive',True,True)
        sample=dict(action='c20_quality',ids=tuple(range(4)),values=np.array([[34,1]]*4,float),
            latency=10.,latency_sem=.02,token='bad')
        with patch('v82_policy.bounds',return_value=s),patch('v80_policy.bounds',return_value=s):
            c.decide(40);c.observe(sample,40);key,reason,_=c.decide(41)
            self.assertEqual(reason,'latched_guard_hold');self.assertEqual(key,'c48_quality')
            self.assertEqual(c.proposal()['r'],.5)
            c.pending=True;c.decide(42)
        self.assertFalse(c.hold_guard);self.assertEqual(c.state,'SEARCH')

    def test_duplicate_attempts_back_off_without_peeking_future(self):
        c,s=controller('backoff',True)
        sample=dict(action='c48_quality',ids=tuple(range(4)),values=np.array([[36,1],[36,1],[36,1],[36,0]],float),
            latency=10.,latency_sem=.02,token='c48_quality0')
        with patch('v82_policy.bounds',return_value=s),patch('v80_policy.bounds',return_value=s):
            for t in (40,45):
                key,reason,_=c.decide(t);self.assertEqual(key,'c48_quality')
                self.assertFalse(c.observe(sample,t)[3])
            key,reason,_=c.decide(50)
        self.assertNotEqual(key,'c48_quality');self.assertGreater(c.blocked_until['c48_quality'],50)


class IntegrationTests(unittest.TestCase):
    def test_adaptive_decision_has_no_oracle_or_future_input(self):
        self.assertEqual(list(inspect.signature(AdaptiveController.decide).parameters),['self','t'])

    def test_adaptive_prefix_does_not_depend_on_future_channel(self):
        bank=BankView(SyntheticRawBank(),20.)
        candidate=dict(name='unit',prior='cold',length=.35,acquisition='frontier',explore_fraction=.35,lipschitz=None)
        j=dict(candidate=candidate,thresholds=[35,.75,100],scenario='unit',snr=20.,role='dev_fit',seed=2,
            replicate=0,watchdog=2,pilot_n=16,method='declared_reset',phase_budget=100,record_snapshots=False,
            exploration=config('adaptive','adaptive',query_budget=24))
        a=run_trace(bank,dict(j,schedule=[(60,'awgn20'),(20,'rayleigh20')]))
        b=run_trace(bank,dict(j,schedule=[(80,'awgn20')]))
        for r1,r2 in zip(a['rows'][:60],b['rows'][:60]):
            for key in ('action','reason','psnr_db','accuracy','exploration_state'):
                self.assertEqual(r1[key],r2[key],key)

    def test_periodic_ablation_matches_v81_action_for_action(self):
        bank=BankView(SyntheticRawBank(),20.)
        candidate=dict(name='unit',prior='cold',length=.35,acquisition='frontier',explore_fraction=.35,lipschitz=None)
        base=dict(candidate=candidate,thresholds=[35,.75,100],schedule=[(12,'awgn20'),(24,'rayleigh20')],
            scenario='unit',snr=20.,role='dev_fit',seed=1,replicate=0,watchdog=2,pilot_n=16,
            method='declared_reset',phase_budget=24,record_snapshots=False)
        a=run_trace(bank,base);b=run_trace(bank,dict(base,exploration=config('periodic_v81','periodic')))
        for r1,r2 in zip(a['rows'],b['rows']):
            for key in ('action','reason','psnr_db','accuracy','query_r','incumbent','raw_violation'):
                self.assertEqual(r1[key],r2[key],key)
        self.assertEqual(a['summary']['proposal'],b['summary']['proposal'])


class ConservativeSelectionTests(unittest.TestCase):
    def setup_case(self):
        baseline=dict(status='completed',scenario='stationary_awgn',replicate=0,role='dev_check',
            thresholds=[35,.75,100],schedule=[(160,'awgn20')],later_violations=0,rounds=160,
            terminal_stable=True,proposal=dict(action='c20_quality',r=20/96),mean_query_r=.25,
            exploration_attempts=30,duplicate_exploration_attempts=5,paused_rounds=0,
            final_r=20/96,last_gap=0.)
        lookup={('dev_check','awgn20','c20_quality'):dict(lower=[36,.8],latency_upper=12)}
        args=SimpleNamespace(max_rate_regression_c=0.,development_risk=.01,mean_r_cost_tolerance=0.)
        return baseline,lookup,args

    def test_larger_deployed_incumbent_rejected_even_if_final_proposal_matches(self):
        b,l,a=self.setup_case();r=dict(b,final_r=21/96,last_gap=1/96,mean_query_r=.24)
        self.assertFalse(score([r],[b],l,a)['qualified'])

    def test_lower_probe_count_cannot_hide_higher_actual_query_cost(self):
        b,l,a=self.setup_case();r=dict(b,mean_query_r=.26,exploration_attempts=10)
        result=score([r],[b],l,a)
        self.assertFalse(result['qualified']);self.assertGreater(result['mean_r_cost_excess'],0)

    def test_same_quality_lower_cost_can_qualify(self):
        b,l,a=self.setup_case();r=dict(b,mean_query_r=.24,exploration_attempts=10)
        self.assertTrue(score([r],[b],l,a)['qualified'])

    def test_validation_matches_confirmation_horizon(self):
        a=SimpleNamespace(snr=20,dev_pre=20,dev_post=60,pre_rounds=60,post_rounds=100,return_rounds=60,standard_only=False)
        checked=streams(a,development=True,validation=True)
        self.assertEqual([sum(n for n,c in s) for name,s in checked],[160,160,160])
        self.assertEqual(checked[-1][1][0][0],60)


if __name__=='__main__':unittest.main()
