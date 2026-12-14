import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

HOME=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HOME))
from run_v90 import parser
from v90_online import AnalyticBackend,OnlineView,qualify_seeds
from v90_study import plan,execute,collect
from v90_control import KnownShiftController
from v84_policy import EventController
from v76_io import read


def args_for(root):
    return SimpleNamespace(output=Path(root),seed=90026,round_images=1000,latency_samples=3,batch_size=128,
        log_every=1000,snrs=[20.],profiles=['P31_A75'],scenarios=['stationary_awgn','stationary_rayleigh','awgn_to_rayleigh','channel_roundtrip'],
        runs=1,pre_rounds=8,post_rounds=12,return_rounds=8,delay_ms=100.,radius_c=3,probe_budget=96,
        min_information=.05,guard_draws=3,audit_draws=3,reference_grid='none',reference_draws=3)


class KnownChangeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.args=args_for(self.root);self.backend=AnalyticBackend(self.args);self.jobs=plan(self.args)
        with contextlib.redirect_stdout(io.StringIO()):self.guards=qualify_seeds(self.backend,20.,self.root/'guards.json')

    def job(self,method='no_reset',scenario='awgn_to_rayleigh'):
        return next(j for j in self.jobs if j['method']==method and j['scenario']==scenario)

    def controller(self,method='no_reset'):
        j=self.job(method);v=OnlineView(self.backend,20.,j,self.guards);g=v.guard(j['thresholds'])
        base=EventController(v.actions,v.prior('awgn20','cold'),j['candidate'],j['thresholds'],1000,g,
            'no_reset',0,12,None,v.draws,exploration=j['exploration'])
        return KnownShiftController(base,method,j['stability']),v

    def sample(self,key,token,good=True):
        return dict(action=key,token=token,ids=tuple(f'u{i}' for i in range(1000)),
            values=np.tile([40. if good else 20.,.95],(1000,1)),latency=9.,latency_sem=.02,
            telemetry=np.array([1e6,1e6]))

    def execute_job(self,job):
        with contextlib.redirect_stdout(io.StringIO()):s=execute(self.backend,job,self.guards,self.root)
        p=self.root/'traces'/s['trace_id']/'rounds.csv'
        with p.open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
        return s,rr

    def test_parser_and_plan_have_no_detector_hyperparameters(self):
        a=vars(parser().parse_args([]))
        self.assertFalse(any('detector' in k or 'cqi' in k for k in a))
        self.assertEqual({j['method'] for j in self.jobs},{'no_reset','reset'})
        self.assertTrue(all('cqi_improvement_db' not in j['stability'] for j in self.jobs))

    def test_online_view_does_not_expose_pilot_telemetry_to_policy(self):
        v=OnlineView(self.backend,20.,self.job(),self.guards)
        s=v.get('rayleigh20','c24_quality',3,0,'confirm')
        self.assertIsNone(s['telemetry']);self.assertNotIn('pilot_evidence_token',s)

    def test_current_neural_query_is_still_fresh_each_round(self):
        v=OnlineView(self.backend,20.,self.job(),self.guards)
        ss=[v.get('rayleigh20','c24_quality',t,0,'confirm') for t in range(6)]
        self.assertEqual(len({s['randomness_seed'] for s in ss}),6)
        self.assertEqual(len({s['token'] for s in ss}),6)

    def test_reset_waits_until_next_decision_after_declaration(self):
        c,v=self.controller('reset');gp=c.gp;store=c.store
        key,reason,snap=c.decide(0)
        c.observe(self.sample(key,'first changed'),0,declared_change=True)
        self.assertTrue(c.pending);self.assertIs(c.gp,gp);self.assertIs(c.store,store)
        self.assertEqual(c.resets,[])
        key,reason,snap=c.decide(1)
        self.assertEqual(key,'c48_quality');self.assertTrue(c.last_reset_applied)
        self.assertIsNot(c.gp,gp);self.assertEqual(len(c.store.rows),0);self.assertEqual(c.resets,[2])

    def test_no_reset_retains_gp_history_after_known_change(self):
        c,v=self.controller();gp=c.gp;store=c.store
        key,reason,snap=c.decide(0);c.observe(self.sample(key,'changed'),0,declared_change=True)
        c.decide(1)
        self.assertIs(c.gp,gp);self.assertIs(c.store,store);self.assertEqual(len(c.store.rows),1)
        self.assertEqual(c.resets,[]);self.assertEqual(c.declarations,[1])

    def test_cqi_variation_cannot_create_a_reset_without_declaration(self):
        c,v=self.controller('reset')
        for t in range(8):
            key,reason,snap=c.decide(t)
            s=self.sample(key,f'packet{t}');s['telemetry']=np.array([(-1)**t*1e9,1e9])
            c.observe(s,t,declared_change=False)
        self.assertIsNone(c.base.detector);self.assertEqual(c.resets,[]);self.assertEqual(c.declarations,[])
        self.assertFalse(c.pending)

    def test_both_methods_expire_past_channel_physical_certificates(self):
        for method in ('no_reset','reset'):
            c,v=self.controller(method)
            c.panels['c47_quality']={'old':self.sample('c47_quality','old')}
            c.blocked['c6_quality']=dict(epoch=0,reason='old channel failure')
            c.observe(self.sample('c20_quality','new'),0,declared_change=True)
            self.assertNotIn('c47_quality',c.panels);self.assertNotIn('c6_quality',c.blocked)
            self.assertEqual(len(c.panels['c20_quality']),1);self.assertEqual(c.epoch,1)

    def test_first_changed_failure_stays_excluded_in_new_channel(self):
        c,v=self.controller()
        c.observe(self.sample('c20_quality','new failed',good=False),0,declared_change=True)
        self.assertIn('c20_quality',c.blocked)
        self.assertEqual(c.blocked['c20_quality']['epoch'],1)
        self.assertEqual(c.blocked['c20_quality']['reason'],'first_changed_channel_QoS_failure')
        self.assertFalse(c._may_probe('c20_quality'))

    def test_no_reset_retains_local_cursor_at_declaration(self):
        c,v=self.controller()
        c.observe(self.sample('c20_quality','new failed',good=False),0,declared_change=True)
        self.assertEqual(c.cursor_c,20);self.assertFalse(c.pending);self.assertTrue(c.recover_up)

    def test_known_shift_trace_has_exact_reset_timing(self):
        s,rr=self.execute_job(self.job('reset','channel_roundtrip'))
        self.assertEqual(s['declarations'],[9,21]);self.assertEqual(s['resets'],[10,22])
        self.assertEqual([int(r['round']) for r in rr if r['reset_before_action']=='True'],[10,22])
        self.assertFalse(s['automatic_change_detector_used'])

    def test_no_reset_trace_has_zero_resets_and_monotone_gp_store(self):
        s,rr=self.execute_job(self.job('no_reset','channel_roundtrip'))
        self.assertEqual(s['declarations'],[9,21]);self.assertEqual(s['resets'],[])
        sizes=[int(r['GP_store_observations']) for r in rr]
        self.assertTrue(all(b==a+1 for a,b in zip(sizes,sizes[1:])))

    def test_stationary_paired_methods_overlap_without_artificial_restarts(self):
        a,aa=self.execute_job(self.job('no_reset','stationary_awgn'))
        b,bb=self.execute_job(self.job('reset','stationary_awgn'))
        self.assertEqual(a['resets'],[]);self.assertEqual(b['resets'],[])
        self.assertEqual(a['declarations'],[]);self.assertEqual(b['declarations'],[])
        for k in ('action','query_r','psnr_db','accuracy','randomness_seed'):
            self.assertEqual([r[k] for r in aa],[r[k] for r in bb],k)

    def test_all_trace_accounting_includes_declarations_and_causal_resets(self):
        for j in self.jobs:self.execute_job(j)
        result=collect(self.root)
        self.assertEqual(result['errors'],[]);self.assertEqual(result['traces'],8)

    def test_completed_trace_resume_has_no_new_measurements(self):
        a,rr=self.execute_job(self.job('reset'));before=self.backend.ledger.queries
        b,bb=self.execute_job(self.job('reset'))
        self.assertEqual(a,b);self.assertEqual(rr,bb);self.assertEqual(before,self.backend.ledger.queries)


if __name__=='__main__':unittest.main()
