from pathlib import Path
import contextlib,io,json,sys,tempfile,unittest
from types import SimpleNamespace
import numpy as np
HOME=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HOME))
from v902_reference import reference_tag,summarize_panels,measure_reference,import_controls
from v901_online import AnalyticBackend
from v76_io import read,write,file_sha
from v89_online import seed_for
from run_v902 import parser


class MeasuredReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.args=SimpleNamespace(output=self.root/'new',round_images=16,reference_cs=[6,48],reference_modes=['quality','balanced'],
            reference_channels=['awgn'],snrs=[20.],reference_draws=3,reference_seed=902026,precision='fp32',batch_size=16,log_every=10000)
        self.backend=AnalyticBackend(self.args)
        write(dict(status='completed'),self.args.output/'traces/x/summary.json')

    def run_reference(self):
        with contextlib.redirect_stdout(io.StringIO()):return measure_reference(self.backend,self.args)

    def ledger(self):return [json.loads(x) for x in (self.args.output/'physical_queries.jsonl').read_text().splitlines()]

    def test_paired_reference_randomness_excludes_R_and_mode(self):
        self.run_reference();entries=self.ledger()
        for d in range(3):
            group=[v for v in entries if v['reference_draw']==d]
            self.assertEqual(len(group),4)
            self.assertEqual(len({v['randomness_seed'] for v in group}),1)
            self.assertEqual(len({v['matched_draw_id'] for v in group}),1)
            self.assertEqual(group[0]['randomness_seed'],seed_for(reference_tag(902026,'awgn20',d)))
        self.assertEqual(len({v['randomness_seed'] for v in entries}),3)

    def test_reference_uses_control_images_never_prior_or_audit(self):
        self.run_reference();manifest=read(self.args.output/'reference_measurements/manifest.json')
        indices=self.backend.roles['confirm'][:16]
        self.assertEqual(manifest['indices'],indices)
        self.assertEqual(manifest['image_ids'],[self.backend.ids[i] for i in indices])
        self.assertTrue(all(v['role']=='reference_matched_confirm' and v['policy_input'] is False for v in self.ledger()))

    def test_reference_does_not_mutate_any_controller_summary(self):
        p=self.args.output/'traces/x/summary.json';before=file_sha(p);self.run_reference()
        self.assertEqual(file_sha(p),before)

    def test_exact_raw_measured_means_and_correct_unique_n(self):
        data=self.run_reference()
        self.assertEqual(len(data),4)
        row=next(v for v in data if v['action']=='c6_quality')
        panels=[]
        for d in range(3):
            with np.load(self.args.output/f'reference_measurements/awgn20/c6_quality/draw_{d:03d}.npz',allow_pickle=False) as z:panels.append(z['values'])
        mean=np.asarray(panels).mean((0,1))
        self.assertAlmostEqual(row['psnr'],mean[0]);self.assertAlmostEqual(row['accuracy'],mean[1])
        self.assertEqual(row['unique_images'],16);self.assertEqual(row['image_evaluations'],48)

    def test_resumed_reference_does_not_repeat_completed_physical_cells(self):
        first=self.run_reference();queries=self.backend.ledger.queries;second=self.run_reference()
        self.assertEqual(first,second);self.assertEqual(self.backend.ledger.queries,queries)
        status=read(self.args.output/'reference_status.json');self.assertEqual(status['new_cells'],0);self.assertEqual(status['resumed_cells'],12)

    def test_completed_cell_corruption_is_rejected(self):
        self.run_reference();p=self.args.output/'reference_measurements/awgn20/c6_quality/draw_000.npz'
        p.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'corrupt'):self.run_reference()

    def test_reference_cannot_run_before_controls(self):
        (self.args.output/'traces/x/summary.json').unlink()
        with self.assertRaisesRegex(ValueError,'Completed control'):self.run_reference()
        self.assertEqual(self.backend.ledger.queries,0)

    def test_reference_cannot_run_after_aborted_controls(self):
        write(dict(status='abstained_no_eligible_action'),self.args.output/'traces/x/summary.json')
        with self.assertRaisesRegex(ValueError,'Unfinished'):self.run_reference()

    def test_reference_cannot_run_while_another_planned_trace_is_missing(self):
        write([dict(example='planned trace')],self.args.output/'plan.json')
        with self.assertRaisesRegex(ValueError,'All planned'):self.run_reference()
        self.assertEqual(self.backend.ledger.queries,0)

    def test_measurement_protocol_change_requires_new_output(self):
        self.run_reference();self.args.reference_draws=4
        with self.assertRaises(ValueError):self.run_reference()

    def test_draw_repeats_do_not_multiply_image_n_or_hide_image_variation(self):
        panel=np.c_[np.arange(10.)+30,[0]*5+[1]*5]
        data=np.stack([panel]*32);s=summarize_panels(data,[9]*32)
        self.assertEqual(s['unique_images'],10);self.assertEqual(s['image_evaluations'],320)
        self.assertEqual(s['accuracy_mc_sem'],0);self.assertGreater(s['accuracy_image_sem'],.1)

    def test_draw_sem_matches_variance_of_draw_means(self):
        values=np.zeros((4,10,2));values[:,:,0]=np.array([30,32,34,36])[:,None]
        values[:,:,1]=np.array([.6,.7,.8,.9])[:,None]
        s=summarize_panels(values,[9]*4)
        self.assertAlmostEqual(s['accuracy_mc_sem'],np.std([.6,.7,.8,.9],ddof=1)/2)

    def test_invalid_physical_statistics_are_rejected(self):
        with self.assertRaises(ValueError):summarize_panels(np.zeros((1,10,2)),[9])
        a=np.zeros((3,10,2));a[0,0,1]=2
        with self.assertRaises(ValueError):summarize_panels(a,[9]*3)

    def source(self):
        p=self.root/'old';p.mkdir();roles=dict(ids=self.backend.ids,roles=self.backend.roles,round_images=16)
        settings=dict(automatic_change_detector_used=False,execution='ANALYTIC_ENGINEERING_FIXTURE',
            args=dict(precision='fp32',batch_size=16),code=read(HOME/'reference_inputs/v90_frozen_core_sha256.json'))
        write(settings,p/'settings.json');write(roles,p/'data_roles.json')
        write(dict(status='completed',accounting=dict(errors=[])),p/'run_status.json')
        write(dict(model_digest=self.backend.selected,provenance=self.backend.provenance),p/'model_provenance.json')
        for name,v in [('summary.json',dict(status='completed')),('job.json',{}),('posterior_snapshots.json',[])]:write(v,p/'traces/a'/name)
        (p/'traces/a/rounds.csv').write_text('round,query_r\n1,0.5\n',encoding='utf-8')
        return p

    def test_control_import_is_read_only_and_no_new_GP_queries(self):
        source=self.source();before={p.relative_to(source):file_sha(p) for p in source.rglob('*') if p.is_file()}
        proof=import_controls(source,self.args.output,self.backend,self.args)
        self.assertEqual(proof['new_control_queries'],0);self.assertEqual(self.backend.ledger.queries,0)
        self.assertEqual(before,{p.relative_to(source):file_sha(p) for p in source.rglob('*') if p.is_file()})

    def test_import_rejects_different_images(self):
        source=self.source();v=read(source/'data_roles.json');v['ids'][0]='different';write(v,source/'data_roles.json')
        with self.assertRaisesRegex(ValueError,'identity'):import_controls(source,self.args.output,self.backend,self.args)

    def test_import_rejects_different_model(self):
        source=self.source();v=read(source/'model_provenance.json');v['model_digest']='wrong';write(v,source/'model_provenance.json')
        with self.assertRaisesRegex(ValueError,'model differ'):import_controls(source,self.args.output,self.backend,self.args)

    def test_import_rejects_automatic_detector(self):
        source=self.source();v=read(source/'settings.json');v['automatic_change_detector_used']=True;write(v,source/'settings.json')
        with self.assertRaisesRegex(ValueError,'without a detector'):import_controls(source,self.args.output,self.backend,self.args)

    def test_defaults_are_dense_actual_measurement_not_interpolation(self):
        a=parser().parse_args([])
        self.assertEqual(a.reference_grid,'full');self.assertEqual(a.reference_draws,32)
        self.assertEqual(a.round_images,1000);self.assertEqual(a.reference_modes,'quality,balanced,slim')


if __name__=='__main__':unittest.main()
