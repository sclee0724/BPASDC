from pathlib import Path
import sys
import inspect
import collections
import types
import tempfile
import json
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v85_recovery import RecoveryController,NoEligibleAction,config,panel_certificate


class StaleBase:
    """Deliberately overoptimistic base GP for the observed V84 failure mode."""
    def __init__(self,a=.75):
        self.method='no_reset';self.thresholds=[35,a,100];self.watchdog=0
        self.guard=dict(key='c48_quality',keys=['c48_quality'],passed=True)
        self.decision_meta={};self.exploration_attempts=0;self.arm_attempts=collections.Counter()
        self.store=types.SimpleNamespace(rows=[]);self.gp=object();self.pending=False;self.resets=[]
        self.seen=set();self.candidate={};self.n=32
        self.snap=dict(keys=['c16_quality','c20_quality','c48_quality'],rates=np.array([16,20,48])/96,
            safe=np.array([True,True,True]),gp_safe=np.array([True,True,True]),incumbent=0,
            mean=np.array([[36,.9,10],[37,.9,10],[40,.9,10]]),expanders=np.array([False,False,True]),minimizers=np.array([True,False,False]))

    def decide(self,t):
        if self.watchdog:key='c48_quality';reason='violation_watchdog';self.watchdog-=1
        else:key='c16_quality';reason='exploit_event_hold'
        self.last_reason=reason
        return key,reason,self.snap

    def observe(self,sample,t,declared_change=False):
        mean=np.r_[sample['values'].mean(0),sample['latency']]
        p,a,d=self.thresholds;bad=[bool(mean[0]<p),bool(mean[1]<a),bool(mean[2]>d)]
        if any(bad):self.watchdog=2
        fresh=sample['token'] not in self.seen
        if fresh:self.store.rows.append(sample);self.seen.add(sample['token'])
        return mean,bad,sample.get('event',dict(alarm=False)),fresh,self.snap


def sample(key,token,p=37.,accuracy=1.,event=None):
    return dict(action=key,ids=tuple(range(32)),values=np.tile([p,accuracy],(32,1)),
        latency=10.,latency_sem=.02,token=token,event=event or dict(alarm=False),
        telemetry=np.array([20.,1.]),pilot_evidence_token='pilot:'+token)


def begin(a=.75):
    b=StaleBase(a);c=RecoveryController(b)
    key,_,_=c.decide(0);c.observe(sample(key,'failure',34),0)
    for t in (1,2):
        key,reason,_=c.decide(t);assert reason=='violation_watchdog'
        c.observe(sample(key,f'anchor{t}',40),t)
    key,_,_=c.decide(3);c.observe(sample(key,'fallback',37),3)
    return c,b


class RecoveryTests(unittest.TestCase):
    def test_normal_operation_never_returns_to_failed_action(self):
        c,b=begin();key,reason,snap=c.decide(3)
        self.assertEqual(key,'c20_quality');self.assertEqual(reason,'quarantine_fallback')
        self.assertFalse(snap['safe'][0]);self.assertTrue(snap['raw_safe'][0])

    def test_failure_is_quarantined_immediately(self):
        b=StaleBase();c=RecoveryController(b);key,_,_=c.decide(0)
        _,_,_,_,after=c.observe(sample(key,'bad',34),0)
        self.assertIn(key,c.blocked);self.assertEqual(after['incumbent'],1)

    def test_only_labelled_validation_can_query_blocked_action(self):
        c,b=begin();key,reason,_=c.decide(4)
        self.assertEqual((key,reason),('c16_quality','quarantine_revalidation'))
        self.assertTrue(c.decision_meta['is_revalidation']);self.assertFalse(c.decision_meta['selected_operational_eligible'])

    def test_failed_validation_stops_repeated_guard_bounce(self):
        c,b=begin();key,_,_=c.decide(4);c.observe(sample(key,'bad-validation',34.5),4)
        for t in range(5,501):
            key,reason,_=c.decide(t)
            self.assertNotEqual(reason,'quarantine_revalidation')
            self.assertNotEqual(key,'c16_quality')
            c.observe(sample(key,f'held-{t}',40 if key.startswith('c48') else 37),t)
        self.assertEqual(len(c.validation_events),1);self.assertEqual(c.validation_events[0]['status'],'failed_measured_qos')

    def test_two_distinct_passes_and_certificate_required_for_release(self):
        c,b=begin()
        for t in (4,5):
            key,reason,_=c.decide(t);self.assertEqual(reason,'quarantine_revalidation')
            c.observe(sample(key,f'good-{t}',37),t)
            self.assertEqual(key not in c.blocked,t==5)
        self.assertTrue(c.release_events[0]['certificate']['passed']);self.assertEqual(c.decide(6)[0],'c16_quality')

    def test_lower_bound_failure_does_not_release_despite_mean_pass(self):
        c,b=begin()
        for t in range(4,10):
            key,_,_=c.decide(t);s=sample(key,f'wide-{t}',35.01)
            s['values'][:,0]=np.tile([34.,36.02],16)
            c.observe(s,t)
        self.assertIn('c16_quality',c.blocked);self.assertEqual(len(c.release_events),0)
        self.assertEqual(c.validation_events[-1]['status'],'inconclusive_or_lower_bound_failed')

    def test_duplicate_tokens_never_count_as_two_panels(self):
        c,b=begin()
        for t in range(4,10):
            key,_,_=c.decide(t);c.observe(sample(key,'same-good',37),t)
        self.assertIn('c16_quality',c.blocked)
        self.assertEqual(c.validation_events[0]['distinct_tokens'],1);self.assertEqual(c.validation_events[0]['queries'],6)

    def test_release_then_fail_does_not_grant_another_trial_same_generation(self):
        c,b=begin()
        for t in (4,5):
            key,_,_=c.decide(t);c.observe(sample(key,f'pass-{t}',37),t)
        key,_,_=c.decide(6);c.observe(sample(key,'failure-again',34),6)
        for t in range(7,40):
            key,reason,_=c.decide(t);self.assertNotEqual(reason,'quarantine_revalidation')
            c.observe(sample(key,f'after-{t}',40 if key.startswith('c48') else 37),t)
        self.assertEqual(len(c.release_events),1)

    def test_observed_improvement_can_open_new_trial_without_gp_reset(self):
        c,b=begin();original_gp=b.gp;original_store=b.store
        key,_,_=c.decide(4);c.observe(sample(key,'fail-reval',34),4)
        for t in (5,6):
            key,_,_=c.decide(t);c.observe(sample(key,f'recovery{t}',40),t)
        key,_,_=c.decide(7)
        ev=dict(alarm=True,detector_center=[17.,5.])
        c.observe(sample(key,'received-improvement',37,event=ev),7)
        self.assertEqual(c.generation,1)
        for t in (8,9):
            key,_,_=c.decide(t);c.observe(sample(key,f'new-anchor{t}',37),t)
        key,reason,_=c.decide(10);self.assertEqual(reason,'quarantine_revalidation')
        c.observe(sample(key,'returned-v1',37),10)
        key,_,_=c.decide(11);c.observe(sample(key,'returned-v2',37),11)
        self.assertNotIn('c16_quality',c.blocked)
        self.assertIs(b.gp,original_gp);self.assertIs(b.store,original_store);self.assertEqual(b.resets,[])

    def test_degrading_or_duplicate_non_alarm_does_not_enable_trial(self):
        c,b=begin()
        for alarm,center in [(True,[22.,1.]),(False,[17.,5.])]:
            c.observe(sample('c20_quality',str(center),37,event=dict(alarm=alarm,detector_center=center)),20)
        self.assertEqual(c.generation,0)

    def test_revalidation_cannot_bypass_original_gp_safety(self):
        c,b=begin();b.snap['safe'][0]=False;b.snap['gp_safe'][0]=False
        for t in (4,80,500):
            key,reason,_=c.decide(t);self.assertNotEqual(key,'c16_quality');self.assertNotEqual(reason,'quarantine_revalidation')

    def test_no_candidates_causes_abstention_not_unsafe_fallback(self):
        c,b=begin()
        for key in b.snap['keys']:c.blocked.setdefault(key,dict(blocked_at=0))
        with self.assertRaises(NoEligibleAction):c.decide(4)

    def test_final_proposal_excludes_quarantined_candidates(self):
        c,b=begin()
        with patch('v85_recovery.bounds',return_value=b.snap):p=c.proposal()
        self.assertEqual(p['action'],'c20_quality');self.assertEqual(p['beta'],3.8)

    def test_image_count_not_multiplied_by_channel_panels(self):
        panels={str(t):sample('c16_quality',str(t),37) for t in (1,2)}
        cert=panel_certificate(panels,[35,.78,100],3.2)
        self.assertEqual(cert['n'],32);self.assertTrue(cert['passed'])

    def test_no_channel_or_future_inputs_in_decision_api(self):
        self.assertEqual(list(inspect.signature(RecoveryController.decide).parameters),['self','t'])

    def test_all_requested_accuracy_targets_can_release_after_valid_evidence(self):
        for a in (.75,.77,.78):
            c,b=begin(a)
            for t in (4,5):
                key,_,_=c.decide(t);c.observe(sample(key,f'{a}-{t}',37),t)
            self.assertNotIn('c16_quality',c.blocked)

    def test_original_no_reset_and_reset_decisions_match_v84(self):
        from v80_bank import BankView,SyntheticRawBank
        from v84_policy import cases
        from v80_trace import run_trace as original
        from v85_trace import run_trace as revised
        for a in (.75,.77,.78):
            for method in ('no_reset','declared_reset','detected_reset'):
                bank=BankView(SyntheticRawBank(),20)
                job=dict(candidate=dict(name='cold',prior='cold',length=.35,explore_fraction=.35,acquisition='frontier',lipschitz=None),
                    thresholds=[35,a,100],role='dev_fit',method=method,watchdog=2,phase_budget=100,pilot_n=16,
                    schedule=[(12,'awgn20'),(24,'rayleigh20')],snr=20,seed=0,replicate=0,scenario='unit',record_snapshots=False,
                    exploration=next(v for v in cases(a) if v['name']=='E_event_local'),recovery=None)
                lock=dict(selected=[dict(pilot_n=16,qualified=True,config=dict(threshold=14.,allowance=1.5,rebase_window=3,cooldown=5))])
                left=original(bank,job,lock);right=revised(bank,job,lock)
                for x,y in zip(left['rows'],right['rows']):
                    for key in ('action','query_r','incumbent','reason','psnr_db','accuracy','raw_violation','reset_before_action'):
                        self.assertEqual(x[key],y[key],(a,method,key))

    def test_trace_abstention_keeps_partial_cost_without_final_audit(self):
        from v80_bank import BankView,SyntheticRawBank
        from v84_policy import cases
        from v85_trace import run_trace
        bank=BankView(SyntheticRawBank(),20)
        job=dict(candidate=dict(name='cold',prior='cold',length=.35,explore_fraction=.35,acquisition='frontier',lipschitz=None),
            thresholds=[35,.75,100],role='confirm',method='no_reset_revalidate',watchdog=2,phase_budget=100,pilot_n=16,
            schedule=[(12,'awgn20'),(24,'rayleigh20')],snr=20,seed=0,replicate=0,scenario='unit',record_snapshots=False,
            exploration=next(v for v in cases(.75) if v['name']=='E_event_local'),recovery=config())
        lock=dict(selected=[dict(pilot_n=16,qualified=True,config=dict(threshold=14.,allowance=1.5,rebase_window=3,cooldown=5))])
        actual=RecoveryController.decide
        def stop_after_one(self,t):
            if t>0:raise NoEligibleAction('unit: no unquarantined candidate')
            return actual(self,t)
        with patch.object(RecoveryController,'decide',stop_after_one):trace=run_trace(bank,job,lock)
        self.assertEqual(trace['summary']['status'],'abstained_no_eligible_action')
        self.assertEqual(trace['summary']['rounds'],1);self.assertEqual(len(trace['rows']),1)
        self.assertEqual(bank.audit_reads,0);self.assertIsNone(trace['summary']['proposal']['action'])

    def test_real_bank_cli_preflight_targets_and_duplicate_lock(self):
        import run_v85
        from v80_bank import BankView,SyntheticRawBank
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp)/'v85';(project/'reference_inputs').mkdir(parents=True)
            lock=dict(bank_fingerprint='unit-bank',selected=[dict(pilot_n=16,qualified=True,config=dict(threshold=14.,allowance=1.5,rebase_window=3,cooldown=5))])
            (project/'reference_inputs/v82_detector_lock.json').write_text(json.dumps(lock),'utf-8')
            duplicate=Path(temp)/'v82/runs/copy/detector_lock.json';duplicate.parent.mkdir(parents=True);duplicate.write_text(json.dumps(lock),'utf-8')
            bank=BankView(SyntheticRawBank(),20);bank.sha256='unit-bank';bank.kind='unit_fixture_for_real_cli'
            source=Path(temp)/'bank';source.mkdir();(source/'manifest.json').write_text('{}','utf-8');out=Path(temp)/'out'
            with patch('run_v85.__file__',str(project/'run_v85.py')),patch('v85_study.bank_from_spec',return_value=bank),patch('v80_common.code_hashes',return_value={}):
                self.assertEqual(run_v85.main(['--bank',str(source),'--output',str(out),'--preflight-only']),0)
            status=json.loads((out/'run_status.json').read_text('utf-8'))
            self.assertEqual(status['requested_accuracy_targets'],[.75,.77,.78])
            self.assertEqual(status['confirm_jobs'],480);self.assertEqual(status['development_jobs'],216)


if __name__=='__main__':unittest.main()
