import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v83_policy import CaseController,cases,lower_rate_utility
from v82_policy import AdaptiveController
from v80_policy import bounds
from v80_bank import SyntheticRawBank,BankView
from lab_gp import cold_prior

def controller(letter='F'):
    actions=[dict(key=f'c{c}_quality',c=c,mode='quality') for c in (10,20,48)]
    profile=dict(name='unit',prior='cold',length=.35,acquisition='frontier',explore_fraction=.35,lipschitz=None)
    c=CaseController(actions,cold_prior(actions),profile,[35,.75,100],750,
        dict(key='c48_quality',keys=['c48_quality'],passed=True),'no_reset',2,100,
        exploration=next(v for v in cases(.75) if v['name'][0]==letter))
    for key in ('c20_quality','c48_quality'):
        for draw in range(2):
            c.store.add(dict(action=key,ids=tuple(range(4)),values=np.array([[36,1],[36,1],[36,1],[36,0]],float),
                latency=10.,latency_sem=.02,token=key+str(draw)))
    c.stable_key='c20_quality';c.stable_count=24;c.bad_history.extend([False]*24);c.fresh_feedback=8
    c.best_direct_rate=20/96;c.last_rate_improvement=1
    s=dict(keys=[v['key'] for v in actions],rates=np.array([10,20,48])/96,incumbent=1,
        lower=np.array([[30,.70,8],[35.5,.80,8],[40,.84,8]]),upper=np.array([[36,.85,12],[36.5,.86,12],[41,.90,12]]),
        mean=np.array([[33,.775,10],[36,.83,10],[40.5,.87,10]]),
        safe=np.array([False,True,True]),gp_safe=np.array([False,True,True]),
        expanders=np.array([False,False,True]),minimizers=np.array([False,True,False]),
        score=np.array([1.,1.,10.]),gain=np.array([0,0,2]),
        population_floor=np.array([.05,.01,.02]),var=np.ones((3,3)),cov=np.array([np.eye(3)]*3))
    return c,s

class CaseTests(unittest.TestCase):
    def test_progress_pause_ignores_irrelevant_freshness(self):
        c,s=controller();c.stale_rounds=0;c.fresh_feedback=100
        with patch('v83_policy.bounds',return_value=s),patch('v82_policy.bounds',return_value=s):
            key,reason,_=c.decide(40)
        self.assertEqual(c.state,'EVIDENCE_PAUSE')
        self.assertEqual(key,'c20_quality');self.assertFalse(c.decision_meta['gp_resolution_claim'])
        self.assertEqual(reason,'exploit_evidence_pause')

    def test_plateau_without_safety_evidence_does_not_pause(self):
        c,s=controller();c.fresh_feedback=1
        with patch('v83_policy.bounds',return_value=s),patch('v82_policy.bounds',return_value=s):c.decide(40)
        self.assertEqual(c.state,'SEARCH')

    def test_pending_reset_clears_old_progress(self):
        c,s=controller();c.pending=True
        with patch('v83_policy.bounds',return_value=s),patch('v82_policy.bounds',return_value=s):
            _,reason,_=c.decide(40)
        self.assertEqual(reason,'three_round_reanchor');self.assertEqual(c.last_rate_improvement,40)
        self.assertEqual(c.state,'SEARCH');self.assertTrue(c.last_reset_applied)

    def test_novelty_block_does_not_query_unsafe_action(self):
        c,s=controller('G');s['score'][0]=1e9
        ix,_,_=c._choose(s,40)
        self.assertTrue(s['safe'][ix]);self.assertNotEqual(ix,0)

    def test_no_lower_rate_candidates_means_zero_utility(self):
        c,s=controller();s['upper'][0,0]=34
        self.assertTrue(np.all(lower_rate_utility(s,c.thresholds)==0))

    def test_utility_rewards_target_correlation_and_accounts_cost(self):
        c,s=controller();s['cov'][:,0,1]=.7;s['cov'][:,0,2]=.7
        u=lower_rate_utility(s,c.thresholds)
        self.assertGreater(u[1],u[2]);self.assertGreater(u[2],0)

    def test_progress_review_still_queries_only_safe_set(self):
        c,s=controller();c.state='EVIDENCE_PAUSE';c.last_review=0
        with patch('v83_policy.bounds',return_value=s),patch('v82_policy.bounds',return_value=s):
            key,reason,before=c.decide(90)
        self.assertTrue(reason.startswith('review_'));self.assertTrue(before['safe'][before['keys'].index(key)])

    def test_no_context_or_future_draw_api(self):
        import inspect
        self.assertEqual(list(inspect.signature(CaseController.decide).parameters),['self','t'])
        self.assertEqual(list(inspect.signature(CaseController._choose).parameters),['self','snap','t'])

    def test_matched_B_actions_equal_v82(self):
        bank=BankView(SyntheticRawBank(),20)
        candidate=dict(name='cold',prior='cold',length=.35,acquisition='frontier',explore_fraction=.35,lipschitz=None)
        guard=bank.guard([35,.75,100]);prior=bank.prior('rayleigh20','cold')
        cfg=next(v for v in cases(.75) if v['name'][0]=='B')
        args=(bank.actions,prior,candidate,[35,.75,100],750,guard,'no_reset',2,100,None,3)
        left=CaseController(*args,exploration=cfg);right=AdaptiveController(*args,exploration=cfg)
        seeds=[bank.get('rayleigh20',key,t,0,'dev_fit',16) for key in guard['keys'] for t in (-3,-2,-1)]
        left.seed(seeds);right.seed(seeds)
        for t in range(120):
            x=left.decide(t);y=right.decide(t)
            self.assertEqual(x[:2],y[:2]);sample=bank.get('rayleigh20',x[0],t,0,'dev_fit',16)
            left.observe(sample,t);right.observe(sample,t)

if __name__=='__main__':unittest.main()
