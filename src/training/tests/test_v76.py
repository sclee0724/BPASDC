"""Synthetic functional/regression tests, never H200/CIFAR performance evidence."""
import copy
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v76_io import bootstrap_legacy,read
bootstrap_legacy()
import numpy as np
import torch
import bpasdc_v6_engine as core
from run_v76 import parser,validate,load_models,compute_profile,preflight
from v76_training import task_priority_gradients,make_optimizer,update,observe,evidence,train_stage,training
from v76_control import make_splits,calibration,certify
from v76_gp import CorrectedGP,snapshot,certificate_ranking,violation_flags,empirical_certificate
from v76_episode import Episode
from correlated_gp import aggregate_observations,cluster_noise
torch.set_num_threads(2)


def neural_setup():
    a = parser().parse_args(['--profile','debug','--cpu-threads','2'])
    validate(a)
    a.log_every=999
    cfg,model,classifier,teacher,_,_ = load_models(a,Path(tempfile.gettempdir())/'v76_test')
    return a,cfg,model,classifier,teacher,core.get_data(cfg)


def fixture():
    actions = [dict(c=c,mode=m) for m in ('slim','balanced','quality') for c in range(6,49)]
    keys = [f"c{a['c']}_{a['mode']}" for a in actions]
    n = len(keys)
    mean = [[30+.2*a['c'],.74+.003*a['c'],2.] for a in actions]
    cal = dict(prior=dict(keys=keys,mean=mean,mean_covariance=np.zeros((3,n,n)).tolist(),
        residual_scale=np.tile([.5,.02,.1],(n,1)).tolist()),length_scale=.22,
        discrepancy_std=np.tile([.05,.005,.02],(n,1)).tolist(),population_floor=[.03,.003,.02])
    cfg = dict(actions=actions,thresholds=[31.,.77,100.],beta=3.2,sem_floor=[.03,.003,.015],
        safety_target='mean',panel_n=200,seed_repeats=2,max_queries=6,rounds=8,latency_weight=.005,
        certificate_images=2250,certificate_sigma=3.5,recommend_probability=.8,seed=76)
    context = dict(channel='analytic',snr_db=20.,source_cohort='synthetic',latency_scope='transceiver_processing',
        model_digest='fake',classifier={'weights':'fake','policy':'identity'},split='synthetic_online')
    def measure(key,seed):
        c = int(key.split('_')[0][1:])
        hard = np.linspace(-.02,.02,200)
        p,a = 30+.2*c+hard,.74+.003*c+hard
        return dict(mean=[float(p.mean()),float(a.mean()),2.],sem=[.01,.003,.02],n=200,
            image_statistics=dict(ids=[f'image:{i}' for i in range(200)],psnr=p.tolist(),accuracy=a.tolist()),
            provenance=dict(context))
    return cfg,cal,context,measure


class NeuralTests(unittest.TestCase):
    def test_parameter_gradient_projection_preserves_task_direction(self):
        w = torch.tensor([1.,2.],requires_grad=True)
        # Recon alone would increase task loss: r=(-2,1), s=(2,-1).
        pixel = -2*w[0]+w[1]
        task = 2*w[0]-w[1]
        grads,stat = task_priority_gradients(pixel,task,[w],ratio=1.)
        self.assertTrue(bool(stat['conflict']))
        self.assertGreater(float(grads[0]@torch.tensor([2.,-1.])),0)
        self.assertGreaterEqual(float(stat['task_direction_dot']),0)

    def test_projection_accepts_disjoint_unused_parameter_paths(self):
        a,b = torch.tensor(1.,requires_grad=True),torch.tensor(2.,requires_grad=True)
        gradients,_ = task_priority_gradients(a*a,b*b,[a,b])
        self.assertTrue(all(g is not None and torch.isfinite(g) for g in gradients))

    def test_preflight_identity_real_width_slicing_update_and_checkpoint(self):
        a,c,m,cls,t,data = neural_setup()
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            c.root=tmp
            result=preflight(m,t,cls,data,c,a)
        self.assertTrue(result['checkpoint_write_read_passed'])
        self.assertTrue(result['optimizer_update_changed_model'])
        self.assertTrue(result['model_restored'])
        macs=[r['decoder_macs'] for r in result['profiles']]
        self.assertLess(macs[0],macs[1]);self.assertLess(macs[1],macs[2])

    def test_adapter_step_changes_only_new_branch_and_preserves_teacher_classifier(self):
        a,c,m,cls,t,data = neural_setup()
        before=core.cpu_state(m);cd,td=core.model_digest(cls),core.model_digest(t)
        opt,_=make_optimizer(m,dict(lr=1e-4),'adapter')
        ema=core.EMA(m,.9)
        x,y=next(iter(core.epoch_loader(data['train'],c,0,0)))
        update(m,t,cls,ema,opt,x,y,c,a,dict(task_ratio=1.),0)
        changed=[k for k,v in m.state_dict().items() if not torch.equal(v.cpu(),before[k])]
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith('semantic_refine.') for k in changed))
        self.assertEqual(core.model_digest(cls),cd);self.assertEqual(core.model_digest(t),td)

    def test_decoder_polish_also_protects_encoder(self):
        a,c,m,cls,t,data = neural_setup()
        before=core.cpu_state(m)
        opt,_=make_optimizer(m,dict(lr=1e-5),'decoder')
        ema=core.EMA(m,.9)
        x,y=next(iter(core.epoch_loader(data['train'],c,0,0)))
        update(m,t,cls,ema,opt,x,y,c,a,dict(task_ratio=2.),0)
        changed=[k for k,v in m.state_dict().items() if not torch.equal(v.cpu(),before[k])]
        self.assertTrue(any(k.startswith('decoder_groups.') for k in changed))
        self.assertTrue(all(not k.startswith(('shared.','encoder_','latent_head.')) for k in changed))

    def test_joint_pilot_updates_encoder_with_original_teacher_payload_preserved(self):
        a,c,m,cls,t,data=neural_setup()
        original=m.encoder_down.weight.detach().clone();td=core.model_digest(t)
        optimizer,info=make_optimizer(m,dict(lr=1e-4),'joint')
        self.assertFalse(info['encoder_frozen'])
        ema=core.EMA(m,.9)
        x,y=next(iter(core.epoch_loader(data['train'],c,0,0)))
        stat=update(m,t,cls,ema,optimizer,x,y,c,a,dict(task_ratio=2.),0)
        self.assertFalse(torch.equal(original,m.encoder_down.weight))
        self.assertEqual(core.model_digest(t),td)
        self.assertTrue(stat['teacher_uses_own_physical_payload'])
        self.assertGreaterEqual(stat['task_direction_dot'],-1e-8)

    def test_resume_reproduces_model_ema_and_optimizer_steps(self):
        a,c,m,cls,t,data = neural_setup()
        original=core.cpu_state(m)
        baseline=observe(t,cls,data['val'],c,[0,1],1)
        recipe=dict(name='resume',lr=1e-4,task_ratio=1.)
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            core.seed_all(100)
            train_stage(m,t,cls,data,c,a,recipe,'adapter',baseline,[0,1],Path(tmp)/'full','fixed',2,2)
            whole=core.safe_load(Path(tmp)/'full/last.pt')
            m.load_state_dict(original);core.seed_all(100)
            with self.assertRaises(InterruptedError):
                train_stage(m,t,cls,data,c,a,recipe,'adapter',baseline,[0,1],Path(tmp)/'resume','fixed',2,2,stop_after=1)
            m.load_state_dict(original);core.seed_all(999)
            train_stage(m,t,cls,data,c,a,recipe,'adapter',baseline,[0,1],Path(tmp)/'resume','fixed',2,2)
            resumed=core.safe_load(Path(tmp)/'resume/last.pt')
            self.assertEqual(whole['step'],resumed['step'])
            for label in ('model','ema'):
                for key in whole[label]:
                    self.assertTrue(torch.equal(whole[label][key],resumed[label][key]),label+':'+key)
            for i,st in whole['optimizer']['state'].items():
                for key,value in st.items():
                    self.assertTrue(torch.equal(value,resumed['optimizer']['state'][i][key]))

    def test_accuracy_collapse_cannot_win_by_psnr_score(self):
        a,c,m,cls,t,data=neural_setup()
        baseline=observe(t,cls,data['val'],c,[0,1],1)
        candidate=baseline.copy()
        candidate['psnr_db']+=5
        baseline['accuracy']=.8
        candidate['accuracy']=.7
        result=evidence(baseline,candidate)
        self.assertFalse(result['guard']);self.assertFalse(result['practical_gain'])

    def test_orchestration_promotion_continuation_polish_and_confirmation_branches(self):
        # Force the validation DECISION only inside this unit test to exercise
        # both control-flow branches. These are not measured performance gains.
        for confirm_passes in (True,False):
            a,c,m,cls,t,data=neural_setup()
            parts=make_splits(data,a.seed)
            original=core.cpu_state(m)
            real_evidence=evidence
            def forced_gate(before,after):
                result=real_evidence(before,after)
                confirmation=set(after.image_id.unique())==set(parts['confirm'])
                result['guard']=True
                result['practical_gain']=confirm_passes if confirmation else True
                return result
            with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()),\
                    patch('v76_training.evidence',side_effect=forced_gate):
                c.root=tmp
                result=training(m,t,cls,data,c,a,parts,'unit_test_forced_control_flow')
                self.assertEqual(result['improved'],confirm_passes)
                self.assertEqual(m.semantic_enabled,confirm_passes)
                folders=list((Path(tmp)/'transceiver').glob('retain_*/report.json'))
                self.assertEqual(len(folders),3)
                completed=[read(p)['completed_epochs'] for p in folders]
                self.assertEqual(sorted(completed),[1,1,2])
                self.assertTrue((Path(tmp)/'transceiver/decoder_polish/report.json').exists())
                self.assertEqual(core.safe_load(Path(tmp)/'transceiver/selected.pt')['selection'],result)
                if not confirm_passes:
                    for name,value in m.state_dict().items():
                        self.assertTrue(torch.equal(value.cpu(),original[name]),name)


class DataCalibrationTests(unittest.TestCase):
    def test_2250_unique_certification_images_disjoint_from_all_current_phases(self):
        data=dict(val=range(2500),gp_fit=range(1250),gp_cal=range(1250))
        parts=make_splits(data,2026)
        self.assertEqual(len(parts['online']),750)
        self.assertEqual(len(parts['tune']),750)
        self.assertEqual(sum(map(len,parts['certificate'].values())),2250)
        for key,indices in parts['certificate'].items():
            other=parts['tune']+parts['confirm'] if key=='val' else (
                parts['prior'] if key=='gp_fit' else parts['bias']+parts['online'])
            self.assertFalse(set(indices)&set(other))

    def test_development_bias_correction_is_pessimistic_and_keeps_uncertainty(self):
        cfg,cal,context,measurement=fixture()
        actions=cfg['actions']
        args=parser().parse_args(['--profile','debug']);validate(args)
        fake_cfg=type('Config',(),dict(profile='debug',seed=2026))()
        parts=dict(prior=list(range(10)),bias=list(range(10)),online=list(range(20)))
        def factory(model,classifier,data,key,indices,cfg,args,snr,label,repeats):
            def call(action,seed):
                m=measurement(action,seed)
                m['n']=len(indices)
                for field in ('ids','psnr','accuracy'):
                    m['image_statistics'][field]=m['image_statistics'][field][:len(indices)]
                if label.startswith('bias'):
                    m['image_statistics']['accuracy']=[v-.04 for v in m['image_statistics']['accuracy']]
                m['mean'][:2]=[float(np.mean(m['image_statistics'][k])) for k in ('psnr','accuracy')]
                return m
            return call
        fake_model=type('Model',(),dict(semantic_enabled=True))()
        with tempfile.TemporaryDirectory() as tmp,patch('v76_control.measure_subset',factory),\
                patch('v76_control.core.model_digest',return_value='fake'),redirect_stdout(io.StringIO()):
            result=calibration(fake_model,None,None,fake_cfg,args,parts,15.,Path(tmp),actions,'fixed')
        offset=np.asarray(result['offset'])
        self.assertTrue((offset[:,:2]<=0).all());self.assertTrue((offset[:,2]>=0).all())
        self.assertLess(offset[:,1].max(),-.03)
        for matrix in result['prior']['mean_covariance']:
            self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(),-1e-10)
        self.assertGreater(np.asarray(result['discrepancy_std'])[:,1].min(),0)
        self.assertFalse(result['independent_coverage_claim'])


class GPTests(unittest.TestCase):
    def test_covariance_psd_and_actual_observation_reduces_uncertainty(self):
        cfg,cal,ctx,measure=fixture()
        gp=CorrectedGP(cfg,cal)
        self.assertGreaterEqual(np.linalg.eigvalsh(gp.covariance[1]).min(),-1e-10)
        _,v0,_=gp.posterior([])
        _,v1,_=gp.posterior([dict(action='c48_quality',source='seed',measurement=measure('c48_quality',1))])
        i=cal['prior']['keys'].index('c48_quality')
        self.assertLess(v1[i,1],v0[i,1]/2)

    def test_mean_and_batch_bounds_are_distinct_and_floor_not_double_counted(self):
        cfg,cal,_,_=fixture()
        s=snapshot(cfg,cal,[])
        np.testing.assert_allclose(s['variance'],np.maximum(s['latent_variance'],np.array(cal['population_floor'])**2))
        self.assertTrue((np.array(s['next_batch_lower'])<np.array(s['mean_lower'])).all())

    def test_repeated_images_do_not_create_independent_population_samples(self):
        cfg,cal,ctx,measure=fixture()
        one=dict(action='c48_quality',source='seed',measurement=measure('c48_quality',1))
        first=aggregate_observations([one])
        many=aggregate_observations([one]*10)
        self.assertEqual(first[0]['n'],many[0]['n'])
        np.testing.assert_allclose(cluster_noise(first)[:2],cluster_noise(many)[:2])

    def test_recommendation_rejects_low_power_boundary_candidate(self):
        cfg,cal,ctx,measure=fixture()
        snap=snapshot(cfg,cal,[])
        ranks=certificate_ranking(cfg,snap,2250,3.5)
        high=next(r for r in ranks if r['action']=='c48_quality')
        low=next(r for r in ranks if r['action']=='c17_quality')
        self.assertTrue(high['eligible']);self.assertFalse(low['eligible'])

    def test_noisy_batch_miss_is_logged_mean_mode_and_aborts_batch_mode(self):
        cfg,_,_,measure=fixture()
        m=measure('c48_quality',1)
        values=np.linspace(.68,.85,200)
        m['image_statistics']['accuracy']=values.tolist();m['mean'][1]=float(values.mean())
        obs=[dict(action='c48_quality',source='online',measurement=m)]
        raw,confirmed,abort=violation_flags(cfg,m,obs,'c48_quality')
        self.assertTrue(raw[1]);self.assertFalse(confirmed[1]);self.assertFalse(abort)
        cfg['safety_target']='batch'
        self.assertTrue(violation_flags(cfg,m,obs,'c48_quality')[2])

    def test_certification_uses_unique_image_count_not_channel_draw_count(self):
        _,_,_,measure=fixture()
        m=measure('c48_quality',1)
        m['n']=1000;m['mean'][1]=.827;m['sem'][1]=.001
        c1=empirical_certificate(m,[31,.79,100],3.5)
        m['n']=2250
        c2=empirical_certificate(m,[31,.79,100],3.5)
        self.assertFalse(c1['passed']);self.assertTrue(c2['passed'])


class EpisodeTests(unittest.TestCase):
    def test_actual_query_resume_reuses_exact_pending_action_and_rng(self):
        cfg,cal,context,measure=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            complete=Episode(cfg,cal,context,Path(tmp)/'whole')
            result=complete.run(measure)
            self.assertEqual(result['rounds'],8)
            self.assertTrue(all(r['selected_gp_safe'] or r['selected_measured_seed_safe'] for r in complete.state['rows']))
            partial=Episode(cfg,cal,context,Path(tmp)/'resume')
            calls=[]
            def fail(key,seed):
                calls.append((key,seed))
                raise InterruptedError('power loss')
            with self.assertRaises(InterruptedError):partial.run(fail)
            resumed=Episode(cfg,cal,context,Path(tmp)/'resume')
            self.assertEqual((resumed.state['pending']['action'],resumed.state['pending']['seed']),calls[0])
            resumed.run(measure)
            self.assertEqual(resumed.state['rows'],complete.state['rows'])
            self.assertEqual(resumed.state['observations'],complete.state['observations'])

    def test_failed_actual_seeds_do_not_allow_prior_only_start(self):
        cfg,cal,context,measure=fixture()
        cfg['thresholds'][1]=.99
        with tempfile.TemporaryDirectory() as tmp:
            result=Episode(cfg,cal,context,tmp).run(measure)
            self.assertEqual(result['status'],'seed_infeasible');self.assertEqual(result['rounds'],0)

    def test_context_and_inconsistent_metric_rejection_before_gp_update(self):
        cfg,cal,context,measure=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            episode=Episode(cfg,cal,context,tmp)
            def bad(action,seed):
                m=measure(action,seed);m['provenance']['model_digest']='another model';return m
            with self.assertRaises(ValueError):episode.run(bad)
            self.assertEqual(len(episode.state['observations']),0)
        with tempfile.TemporaryDirectory() as tmp:
            episode=Episode(cfg,cal,context,tmp)
            def inconsistent(action,seed):
                m=measure(action,seed);m['mean'][1]=.99;return m
            with self.assertRaises(ValueError):episode.run(inconsistent)
            self.assertEqual(len(episode.state['observations']),0)

    def test_batch_mode_aborts_and_exports_the_actual_violation(self):
        cfg,cal,context,measure=fixture();cfg['safety_target']='batch'
        count=0
        def bad_online(key,seed):
            nonlocal count
            count+=1
            m=measure(key,seed)
            if count>6:
                m['mean'][1]=.3;m['image_statistics']['accuracy']=[.3]*200
            return m
        with tempfile.TemporaryDirectory() as tmp:
            result=Episode(cfg,cal,context,tmp).run(bad_online)
            self.assertEqual(result['status'],'aborted_batch_violation')
            self.assertEqual(result['raw_batch_violation_count'],1)
            self.assertIsNone(result['gp_proposal'])

    def test_mean_mode_stops_on_strong_infeasibility_evidence(self):
        cfg,cal,context,measure=fixture()
        count=0
        def bad_online(key,seed):
            nonlocal count
            count+=1
            m=measure(key,seed)
            if count>6:
                m['mean'][1]=.3;m['image_statistics']['accuracy']=[.3]*200
            return m
        with tempfile.TemporaryDirectory() as tmp:
            result=Episode(cfg,cal,context,tmp).run(bad_online)
            self.assertEqual(result['status'],'aborted_mean_infeasibility_evidence')
            self.assertEqual(result['statistically_confirmed_mean_violation_count'],1)
            self.assertEqual(result['raw_batch_violation_count'],1)

    def test_test_split_and_changed_resume_recipe_are_rejected(self):
        cfg,cal,context,measure=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                Episode(cfg,cal,dict(context,split='canonical_test'),tmp)
            Episode(cfg,cal,context,tmp)
            modified=copy.deepcopy(cfg);modified['beta']=3.3
            with self.assertRaises(ValueError):Episode(modified,cal,context,tmp)

    def test_final_certification_resume_and_explicit_higher_rate_backoff(self):
        cfg,cal,context,measure=fixture()
        measure.context=context
        calls=[]
        def failing(key,seed):
            calls.append((key,seed))
            if len(calls)==2:raise InterruptedError('certification power loss')
            return measure(key,seed)
        failing.context=context
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InterruptedError):certify('c20_slim',failing,cfg,Path(tmp),100)
            saved=read(Path(tmp)/'certification.json')
            self.assertEqual(len(saved['checks']),1)
            result=certify('c20_slim',measure,cfg,Path(tmp),100)
            self.assertFalse(result['first_proposal_passed'])
            self.assertTrue(result['backoff_used'])
            self.assertEqual(result['recommended_action'],'c48_quality')
            self.assertEqual(len(result['checks']),3)


if __name__=='__main__':
    unittest.main(verbosity=2)
