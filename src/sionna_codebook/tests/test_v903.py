from pathlib import Path
import contextlib,io,math,json,sys,tempfile,unittest
from types import SimpleNamespace
import numpy as np
HOME=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HOME))
from v76_io import write,read,file_sha
from run_v903 import parser
from v903_study import plan
from v903_online import qualify_pool,variant_guard,warmup_schedule,OnlineView
from v903_trace import run_trace
from v90_trace import run_trace as original_trace
from v90_online import OnlineView as OriginalView
from v89_online import AnalyticBackend,average_samples,seed_for
from lab_data import digest


class TrapBackend(AnalyticBackend):
    """Explicit controlled stress function; never trained neural evidence."""
    kind='analytic_single_anchor_trap_NOT_NEURAL'
    def measure(self,context,key,role,indices,tag,meta=None):
        c=int(key.split('_')[0][1:]);mode=key.split('_')[1];seed=seed_for(tag)
        level=25+11.35*(1-math.exp(-c/16))/(1-math.exp(-3))
        level+=2 if context.startswith('awgn') else 0
        level-={'quality':0,'balanced':.2,'slim':.8}[mode]
        rng=np.random.default_rng(seed);n=len(indices)
        difficulty=np.random.default_rng(2026).normal(size=5000)[indices]
        difficulty=difficulty-difficulty.mean()
        values=np.c_[level+2.5*difficulty+rng.normal(0,.02,n),rng.random(n)<.835]
        ids=tuple(self.ids[i] for i in indices);token=digest([context,key,role,ids,tag])
        self.ledger.record(dict(context=context,action=key,role=role,source_kind=self.kind,images=n,model_forward_calls=0,
            randomness_seed=seed,randomness_key=digest(tag),token=token,logical_tag=tag,
            wall_seconds=0.,processing_ms=9.,mean_psnr=float(values[:,0].mean()),mean_accuracy=float(values[:,1].mean()),**(meta or {})))
        return dict(action=key,ids=ids,values=values,latency=9.,latency_sem=.02,token=token,cqi=np.ones(n),
            randomness_seed=seed,randomness_key=digest(tag),neural_forward_calls=0,neural_images=0,measurement_wall_seconds=0.)


class SafeSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.args=parser().parse_args([])
        cls.args.output=cls.root;cls.args.snrs=[15.];cls.args.profiles=['P35_A78']
        cls.args.scenarios=['stationary_rayleigh','awgn_to_rayleigh'];cls.args.runs=1
        cls.args.pre_rounds=30;cls.args.post_rounds=70;cls.args.return_rounds=30
        cls.args.initialization_variants=['baseline','max_repeat','diverse'];cls.args.anchor_cs=[44,46,48]
        cls.args.log_every=100000;cls.backend=TrapBackend(cls.args);cls.jobs=plan(cls.args)
        with contextlib.redirect_stdout(io.StringIO()):cls.pool=qualify_pool(cls.backend,15.,cls.args)
        cls.results={}
        for method in ['no_reset','reset']:
            for variant in ['baseline','max_repeat','diverse']:
                job=cls.job(variant,method)
                view=OnlineView(cls.backend,15.,job,cls.pool)
                with contextlib.redirect_stdout(io.StringIO()):cls.results[(variant,method)]=run_trace(view,job)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    @classmethod
    def job(cls,variant='baseline',method='no_reset',scenario='stationary_rayleigh'):
        return next(j for j in cls.jobs if j['initialization_variant']==variant and j['method']==method and j['scenario']==scenario)

    def test_fixed_gp_beta_and_length_identical_across_variants(self):
        for job in self.jobs:
            self.assertEqual(job['candidate']['length'],.35)
            self.assertEqual(job['stability']['beta'],3.2)
            self.assertEqual(job['candidate']['prior'],'cold')

    def test_baseline_only_receives_original_maximum_qualification(self):
        g=variant_guard(self.pool,self.job())
        self.assertTrue(all(k.startswith('c48_') for k in g['keys']))
        self.assertTrue(all(k.startswith('c48_') for k in g['certificates']))

    def test_only_successfully_certified_diverse_seeds_are_admitted(self):
        g=variant_guard(self.pool,self.job('diverse'))
        self.assertTrue(any(k.startswith('c44_') or k.startswith('c46_') for k in g['keys']))
        for key in g['keys']:self.assertTrue(all(c['passed'] for c in g['certificates'][key]))

    def test_failed_qualification_is_reported_and_excluded(self):
        import copy
        pool=copy.deepcopy(self.pool)
        for ctx in pool:
            for p in pool[ctx]['c44_quality']:p['values'][:,0]=20.
        g=variant_guard(pool,self.job('diverse'))
        self.assertNotIn('c44_quality',g['keys']);self.assertIn('c44_quality',g['rejected_initial_candidates'])
        self.assertGreater(g['qualification_batch_mean_violations'],0)

    def test_max_repeat_and_diverse_have_equal_qualification_cost(self):
        a=variant_guard(self.pool,self.job('max_repeat'));b=variant_guard(self.pool,self.job('diverse'))
        self.assertEqual(a['qualification_queries'],b['qualification_queries'])
        self.assertEqual(a['qualification_images'],b['qualification_images'])

    def test_augmented_initialization_costs_are_equal_even_if_some_seeds_fail(self):
        for v in ['max_repeat','diverse']:
            j=self.job(v);g=variant_guard(self.pool,j);schedule=warmup_schedule(g,j)
            self.assertEqual(len(schedule),27);self.assertEqual(len(set(schedule)),27)
        j=self.job();g=variant_guard(self.pool,j)
        self.assertEqual(len(warmup_schedule(g,j)),3*len(g['keys']))

    def test_fixture_has_original_single_point_trap(self):
        for method in ['no_reset','reset']:
            for v in ['baseline','max_repeat']:
                rows=self.results[v,method]['rows']
                self.assertTrue(all(r['query_r']==.5 for r in rows[15:]))

    def test_diverse_seeds_escape_without_weakening_the_gp_bound(self):
        for method in ['no_reset','reset']:
            result=self.results['diverse',method];rows=result['rows']
            self.assertEqual(result['summary']['status'],'completed')
            self.assertLess(rows[-1]['query_r'],.44)
            self.assertTrue(result['summary']['audited_recommendation_below_initial_seeds'])
            self.assertTrue(all(r['selected_direct_gp_safe'] or r['selected_prequalified_guard'] or r['selected_current_empirical_certificate'] for r in rows))

    def test_newly_proposed_unknown_seed_is_never_silently_admitted(self):
        j=self.job('diverse');g=variant_guard(self.pool,j)
        self.assertTrue(all(int(k.split('_')[0][1:]) in [44,46,48] for k in g['keys']))
        self.assertTrue(all(c['beta']==3.2 for cc in g['certificates'].values() for c in cc))

    def test_fresh_gp_observations_and_no_reset_history_retention(self):
        for v in ['baseline','max_repeat','diverse']:
            rr=self.results[v,'no_reset']['rows']
            self.assertTrue(all(r['new_gp_evidence'] and not r['reset_before_action'] for r in rr))
            self.assertEqual(len({r['measurement_token'] for r in rr}),len(rr))
            counts=[r['GP_store_observations'] for r in rr]
            self.assertTrue(all(b==a+1 for a,b in zip(counts,counts[1:])))

    def test_statistical_image_n_is_not_multiplied_by_initial_repeats(self):
        g=variant_guard(self.pool,self.job('max_repeat'))
        self.assertTrue(all(c['n']==750 for cc in g['certificates'].values() for c in cc))

    def test_baseline_reproduces_original_controller_decisions(self):
        j=self.job();oldguards={ctx:{k:average_samples(panels[:3]) for k,panels in aa.items() if k.startswith('c48_')} for ctx,aa in self.pool.items()}
        view=OriginalView(self.backend,15.,j,oldguards)
        with contextlib.redirect_stdout(io.StringIO()):original=original_trace(view,j)
        rr=self.results['baseline','no_reset']['rows']
        self.assertEqual([r['action'] for r in original['rows']],[r['action'] for r in rr])
        self.assertEqual([r['psnr_db'] for r in original['rows']],[r['psnr_db'] for r in rr])

    def test_physical_streams_are_paired_across_all_variants_and_methods(self):
        samples=[]
        for method in ['no_reset','reset']:
            for v in ['baseline','max_repeat','diverse']:
                j=self.job(v,method);view=OnlineView(self.backend,15.,j,self.pool)
                with contextlib.redirect_stdout(io.StringIO()):samples.append(view.get('rayleigh15','c46_quality',40,j['seed'],'confirm'))
        self.assertEqual(len({s['randomness_seed'] for s in samples}),1)
        self.assertTrue(all(np.array_equal(s['values'],samples[0]['values']) for s in samples))

    def test_reference_is_absent_from_initialization_api(self):
        j=self.job('diverse');view=OnlineView(self.backend,15.,j,self.pool)
        self.assertEqual(view.prior('rayleigh15','cold')['fit_scope'],'predeclared broad cold-start prior; no offline lower-rate function values')
        self.assertTrue(view.reference('rayleigh15',j['thresholds'],'confirm')['r_star'] is None)

    def test_channel_change_keeps_no_reset_history_and_resets_next_decision_only(self):
        for method in ['no_reset','reset']:
            j=self.job('diverse',method,'awgn_to_rayleigh');view=OnlineView(self.backend,15.,j,self.pool)
            with contextlib.redirect_stdout(io.StringIO()):r=run_trace(view,j)
            self.assertEqual(r['summary']['declarations'],[31])
            self.assertEqual(r['summary']['resets'],[32] if method=='reset' else [])
            self.assertFalse(r['rows'][30]['reset_before_action'])
            self.assertTrue(all(not x['automatic_change_detector_used'] for x in r['rows']))


class ReferenceReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.source=self.root/'old';self.target=self.root/'new'
        self.args=SimpleNamespace(output=self.target,round_images=1000,precision='bf16',batch_size=128,
            snrs=[15.],reference_channels=['rayleigh'],reference_modes=['quality'],reference_cs=[6,48],reference_draws=2)
        self.backend=AnalyticBackend(self.args)
        ids=[self.backend.ids[i] for i in self.backend.roles['confirm']]
        write(dict(status='completed'),self.source/'reference_status.json')
        write(dict(model_digest=self.backend.selected,provenance=self.backend.provenance),self.source/'model_provenance.json')
        write(dict(policy_input=False,model_digest=self.backend.selected,image_ids=ids,precision='bf16',batch_size=128,draws=2,
            contexts=['rayleigh15'],cs=[6,48],modes=['quality'],source_kind=self.backend.kind),self.source/'reference_measurements/manifest.json')
        from v80_common import csvout
        csvout([dict(context='rayleigh15',mode='quality',c=c,action=f'c{c}_quality',unique_images=1000,fresh_channel_draws=2,policy_input=False) for c in [6,48]],self.source/'measured_reference_summary.csv')
        csvout([dict(context='rayleigh15',action=f'c{c}_quality',draw=d) for c in [6,48] for d in range(2)],self.source/'reference_draw_means.csv')

    def terminal(self):write(dict(status='completed'),self.target/'traces/finished/summary.json')

    def test_metadata_preflight_does_not_read_response_values(self):
        from v903_reference import validate_reference_metadata
        (self.source/'measured_reference_summary.csv').write_text('Not valid response CSV',encoding='utf-8')
        proof=validate_reference_metadata(self.source,self.backend,self.args)
        self.assertIs(proof['response_values_read'],False)

    def test_response_import_requires_new_controls_to_be_terminal(self):
        from v903_reference import import_reference
        with self.assertRaisesRegex(ValueError,'Terminal control'):import_reference(self.source,self.target,self.backend,self.args)

    def test_reference_import_is_read_only_and_not_a_new_physical_measurement(self):
        from v903_reference import import_reference
        self.terminal();before={str(p.relative_to(self.source)):file_sha(p) for p in self.source.rglob('*') if p.is_file()}
        import_reference(self.source,self.target,self.backend,self.args)
        self.assertEqual(self.backend.ledger.queries,0)
        self.assertEqual(read(self.target/'reference_status.json')['new_cells'],0)
        self.assertEqual(before,{str(p.relative_to(self.source)):file_sha(p) for p in self.source.rglob('*') if p.is_file()})

    def test_reused_curve_with_different_images_is_rejected(self):
        from v903_reference import validate_reference_metadata
        p=self.source/'reference_measurements/manifest.json';v=read(p);v['image_ids'][0]='wrong';write(v,p)
        with self.assertRaisesRegex(ValueError,'identity'):validate_reference_metadata(self.source,self.backend,self.args)


if __name__=='__main__':unittest.main()
