from pathlib import Path
import contextlib,copy,io,sys,tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
HOME=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HOME))
from lab_gp import domain,cold_prior
from lab_data import certificate,digest
from v84_policy import EventController,cases
from v87_local import config
from v90_control import KnownShiftController
from v904_final import finalize,snapshot
from v904_trace import run_trace
from v90_trace import run_trace as old_trace
from v904_online import OnlineView
from v89_online import AnalyticBackend
from v904_study import plan
from run_v904 import parser


def sample(key,n=1000,correct=795,p=32.5,index=0):
    values=np.c_[np.full(n,p),np.arange(n)<correct].astype(float)
    return dict(action=key,ids=tuple('id'+str(i) for i in range(n)),values=values,
        latency=9.,latency_sem=.02,token=digest([key,index,correct,p]),telemetry=None,
        randomness_seed=index+100,randomness_key=digest(['random',index]),
        neural_forward_calls=0,neural_images=0,measurement_wall_seconds=0.)


def endpoint():
    actions=domain();candidate=dict(name='cold',prior='cold',length=.35,explore_fraction=.35,acquisition='frontier',lipschitz=None)
    guard=dict(key='c48_quality',keys=['c48_quality'],passed=True)
    exploration=next(v for v in cases(.75,.05,3) if v['name']=='E_event_local')
    base=EventController(actions,cold_prior(actions),candidate,[31.,.75,100.],1000,guard,'no_reset',0,100,None,240,exploration=exploration)
    controller=KnownShiftController(base,'no_reset',config())
    key='c33_quality';panels={}
    for i in range(2):
        s=sample(key,index=i);base.store.add(s);panels[s['token']]=s
    # Retained GP-only observations make one neighbour conditionally eligible,
    # without supplying a current-channel physical certificate for that arm.
    for i in range(2):base.store.add(sample('c34_quality',index=100+i))
    controller.panels[key]=panels
    from v85_recovery import panel_certificate
    controller.certificates[key]=panel_certificate(panels,controller.thresholds,3.2)
    controller.center_key=key;controller.cursor_c=33;controller.started=True
    return controller


class View:
    def __init__(self,correct=835,p=33.5):self.calls=[];self.correct=correct;self.p=p;self.audit_reads=0
    def completion_get(self,context,key,index):
        self.calls.append((context,key,index))
        return sample(key,correct=self.correct,p=self.p,index=1000+index)
    def audit(self,*args):raise AssertionError('Audit cannot enter terminal candidate selection')


def job(name):return dict(finisher=name,completion_radius_c=6,completion_per_arm=4)


class EndpointTests(unittest.TestCase):
    def test_fixture_reproduces_guard_only_proposal_at_small_operating_rate(self):
        c=endpoint();self.assertTrue(c._qualified('c33_quality'));self.assertEqual(c.proposal()['r'],.5)

    def test_zero_budget_alignment_selects_current_certified_candidate(self):
        c=endpoint();v=View();r=finalize(c,v,job('aligned0'),160,'rayleigh10')
        self.assertEqual(r['proposal']['action'],'c33_quality');self.assertEqual(v.calls,[])
        self.assertEqual(r['proposal']['audit_beta'],3.2)
        self.assertTrue(r['proposal']['final_independent_audit_pending'])

    def test_legacy_is_exact_original_proposal(self):
        c=endpoint();before=c.proposal();v=View();r=finalize(c,v,job('legacy'),160,'rayleigh10')
        self.assertEqual(r['proposal'],before);self.assertEqual(len(c.store.rows),4);self.assertEqual(v.calls,[])

    def test_local_completion_finds_strict_nearby_candidate(self):
        c=endpoint();v=View();r=finalize(c,v,job('local12'),160,'rayleigh10')
        self.assertEqual(r['status'],'local_strict_candidate_ready')
        self.assertLess(r['proposal']['r'],.5);self.assertGreater(r['proposal']['r'],33/96)
        self.assertTrue(r['rows'][-1]['strict_precheck_passed']);self.assertLessEqual(len(v.calls),12)

    def test_completion_uses_unchanged_safety_eligibility(self):
        c=endpoint();r=finalize(c,View(),job('local24'),160,'rayleigh10')
        self.assertTrue(all(v['selected_direct_gp_safe'] or v['selected_current_empirical_certificate'] for v in r['rows']))
        self.assertTrue(all(33<=int(v['action'].split('_')[0][1:])<=39 for v in r['rows']))

    def test_completion_does_not_reset_or_delete_no_reset_history(self):
        c=endpoint();tokens=set(c.store.seen);r=finalize(c,View(),job('local24'),160,'rayleigh10')
        self.assertTrue(tokens<=c.store.seen);self.assertEqual(c.resets,[])
        self.assertEqual(len(c.store.rows),4+len(r['rows']))

    def test_unseen_unsafe_neighbours_are_not_authorized_by_larger_rate(self):
        c=endpoint();raw=snapshot(c);raw['safe'][:]=False;raw['gp_safe'][:]=False
        v=View()
        with patch('v904_final.snapshot',return_value=raw):r=finalize(c,v,job('local24'),160,'rayleigh10')
        self.assertEqual(v.calls,[]);self.assertEqual(r['proposal']['action'],'c33_quality')
        self.assertIn('no_further_original_safe_local_candidate',r['stop_reasons'])

    def test_failed_completion_query_is_charged_and_not_retried(self):
        c=endpoint();v=View(p=20.);r=finalize(c,v,job('local24'),160,'rayleigh10')
        self.assertTrue(any(x['raw_violation'] for x in r['rows']))
        actions=[x[1] for x in v.calls];self.assertEqual(len(actions),len(set(actions)))
        self.assertTrue(all(k in c.blocked for k in actions))

    def test_budget_and_per_arm_caps_cannot_be_exceeded(self):
        c=endpoint();v=View(correct=795);r=finalize(c,v,job('local12'),160,'rayleigh10')
        self.assertLessEqual(len(v.calls),12)
        from collections import Counter
        self.assertTrue(all(n<=4 for n in Counter(x[1] for x in v.calls).values()))

    def test_fixed_image_count_is_not_multiplied_by_completion_draws(self):
        c=endpoint();r=finalize(c,View(),job('local24'),160,'rayleigh10')
        self.assertEqual(r['proposal']['empirical_certificate']['n'],1000)

    def test_no_reference_or_audit_read_occurs_before_candidate_freeze(self):
        c=endpoint();v=View();r=finalize(c,v,job('local12'),160,'rayleigh10')
        self.assertEqual(r['audit_data_reads'],0);self.assertEqual(r['reference_data_reads'],0)
        self.assertEqual(v.audit_reads,0)

    def test_guard_remains_when_no_current_small_candidate_exists(self):
        c=endpoint();c.panels={};c.certificates={};r=finalize(c,View(),job('local24'),160,'rayleigh10')
        self.assertEqual(r['proposal']['r'],.5);self.assertEqual(r['status'],'no_current_nonmax_certificate')

    def test_interruption_during_completion_is_not_reported_success(self):
        with self.assertRaises(KeyboardInterrupt):finalize(endpoint(),View(),job('local12'),160,'rayleigh10',stop=lambda:True)


class PrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        a=parser().parse_args([]);a.output=cls.root;a.snrs=[20.];a.profiles=['P31_A75'];a.scenarios=['awgn_to_rayleigh']
        a.runs=1;a.pre_rounds=12;a.post_rounds=28;a.return_rounds=12;a.log_every=100000
        a.finishers=['legacy','aligned0','local12','local24'];cls.args=a;cls.backend=AnalyticBackend(a)
        from v901_online import qualify_seeds
        with contextlib.redirect_stdout(io.StringIO()):cls.guards=qualify_seeds(cls.backend,20.,cls.root/'guards.json')
        cls.jobs=plan(a);cls.results={}
        for j in cls.jobs:
            v=OnlineView(cls.backend,20.,j,cls.guards)
            with contextlib.redirect_stdout(io.StringIO()):cls.results[(j['method'],j['finisher'])]=run_trace(v,j)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_all_four_finishers_have_identical_control_decisions(self):
        for method in ['no_reset','reset']:
            base=self.results[method,'legacy']['rows']
            for name in ['aligned0','local12','local24']:
                rr=self.results[method,name]['rows']
                self.assertEqual([(v['action'],v['psnr_db'],v['accuracy']) for v in base],[(v['action'],v['psnr_db'],v['accuracy']) for v in rr])

    def test_legacy_reproduces_original_v902_trace(self):
        for method in ['no_reset','reset']:
            j=next(j for j in self.jobs if j['method']==method and j['finisher']=='legacy')
            v=OnlineView(self.backend,20.,j,self.guards)
            with contextlib.redirect_stdout(io.StringIO()):old=old_trace(v,j)
            new=self.results[method,'legacy']
            self.assertEqual(old['proposal'] if 'proposal' in old else old['summary']['proposal'],new['summary']['proposal'])
            self.assertEqual([v['action'] for v in old['rows']],[v['action'] for v in new['rows']])
            self.assertEqual(old['summary']['recommendation'],new['summary']['recommendation'])

    def test_known_channel_reset_timing_is_unchanged(self):
        for method in ['no_reset','reset']:
            for name in self.args.finishers:
                s=self.results[method,name]['summary']
                self.assertEqual(s['declarations'],[13]);self.assertEqual(s['resets'],[14] if method=='reset' else [])

    def test_independent_audit_beta_and_call_count_unchanged(self):
        for method in ['no_reset','reset']:
            for name in self.args.finishers:
                s=self.results[method,name]['summary']
                self.assertEqual(s['audit_beta'],3.2);self.assertEqual(s['recommendation']['certificate']['beta'],3.2)
                self.assertEqual(s['recommendation']['certificate']['n'],1250)
                self.assertFalse(s['recommendation']['alternative_candidate_after_audit'])

    def test_failing_audit_abstains_without_second_candidate(self):
        backend=AnalyticBackend(self.args);original=backend.measure
        def fail(*args,**kwargs):
            s=original(*args,**kwargs)
            if args[2]=='audit':s['values'][:,1]=0.
            return s
        backend.measure=fail;j=self.jobs[1];view=OnlineView(backend,20.,j,self.guards)
        with contextlib.redirect_stdout(io.StringIO()):result=run_trace(view,j)
        self.assertEqual(result['summary']['recommendation_status'],'abstain_audit_failed')
        self.assertIsNone(result['summary']['recommended_r']);self.assertEqual(view.audit_reads,1)

    def test_terminal_randomness_paired_across_methods_and_budgets(self):
        samples=[OnlineView(self.backend,20.,j,self.guards).completion_get('rayleigh20','c34_quality',0) for j in self.jobs]
        self.assertEqual(len({s['randomness_seed'] for s in samples}),1)
        self.assertTrue(all(np.array_equal(s['values'],samples[0]['values']) for s in samples))


if __name__=='__main__':unittest.main()
