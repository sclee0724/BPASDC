import copy,json,tempfile,unittest
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v88_bank import context_view,load_bank,synthetic_view
from lab_bank import atomic_npz,roles_for_ids
from lab_gp import domain
from lab_data import digest
from v76_io import write,file_sha,read


def disk_bank(path,contexts,model='a'*64,precision='bf16'):
    ids=[f'unit:{i}' for i in range(5000)]
    spec=dict(version='unit-only',synthetic_fixture=True,canonical_test_images_used=False,
        model_digest=model,classifier={'weights':'b'*64},ids=ids,roles=roles_for_ids(ids),draws=3,
        batch_size=128,precision=precision,semantic_refinement_enabled=True,contexts=contexts,hardware={'test':True})
    cells={};timing={}
    for ctx in contexts:
        for arm in domain():timing[ctx+'/'+arm['key']]=dict(processing_ms=8.,processing_sem_ms=.02)
        name=ctx+'/c16_quality/00.npz'
        atomic_npz(path/name,psnr=np.repeat(35.,5000),correct=np.ones(5000,dtype='u1'),
            pilot_cqi=np.repeat(15.,5000),fingerprint=np.array(digest(spec)))
        cells[name]=dict(sha256=file_sha(path/name),images=5000)
    write(dict(spec=spec,cells=cells,timing=timing,complete=True),path/'manifest.json')
    return path


class ContextBankTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def test_original_bank_identity_is_kept_for_already_measured_pair(self):
        bank=disk_bank(self.root/'old',['awgn20','rayleigh20'])
        result=context_view([bank],['awgn20','rayleigh20'],self.root/'view')
        self.assertEqual(result,bank.resolve())

    def test_composite_delegates_original_fingerprints_without_rewriting_cells(self):
        old=disk_bank(self.root/'old',['awgn15','rayleigh20'])
        new=disk_bank(self.root/'new',['rayleigh15'])
        hashes={str(p):file_sha(p) for base in (old,new) for p in base.rglob('*') if p.is_file()}
        result=context_view([old,new],['awgn15','rayleigh15'],self.root/'view')
        bank=load_bank(result)
        self.assertEqual(bank.contexts,['awgn15','rayleigh15'])
        a,_=bank.cell('awgn15','c16_quality',0);b,_=bank.cell('rayleigh15','c16_quality',0)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(hashes,{str(p):file_sha(p) for base in (old,new) for p in base.rglob('*') if p.is_file()})

    def test_missing_Rayleigh15_does_not_reuse_Rayleigh20(self):
        old=disk_bank(self.root/'old',['awgn15','rayleigh20'])
        with self.assertRaisesRegex(ValueError,'rayleigh15'):context_view([old],['awgn15','rayleigh15'],self.root/'view')

    def test_different_model_cannot_be_combined(self):
        old=disk_bank(self.root/'old',['awgn15']);new=disk_bank(self.root/'new',['rayleigh15'],model='c'*64)
        with self.assertRaisesRegex(ValueError,'model_digest'):context_view([old,new],['awgn15','rayleigh15'],self.root/'view')

    def test_different_precision_cannot_be_combined(self):
        old=disk_bank(self.root/'old',['awgn15']);new=disk_bank(self.root/'new',['rayleigh15'],precision='fp32')
        with self.assertRaisesRegex(ValueError,'precision'):context_view([old,new],['awgn15','rayleigh15'],self.root/'view')

    def test_component_manifest_change_is_detected(self):
        old=disk_bank(self.root/'old',['awgn15']);new=disk_bank(self.root/'new',['rayleigh15'])
        view=context_view([old,new],['awgn15','rayleigh15'],self.root/'view')
        m=read(new/'manifest.json');m['changed']=True;write(m,new/'manifest.json')
        with self.assertRaisesRegex(ValueError,'manifest changed'):load_bank(view)

    def test_corrupt_physical_cell_is_detected_through_view(self):
        old=disk_bank(self.root/'old',['awgn15']);new=disk_bank(self.root/'new',['rayleigh15'])
        view=context_view([old,new],['awgn15','rayleigh15'],self.root/'view')
        with (new/'rayleigh15/c16_quality/00.npz').open('ab') as f:f.write(b'corrupted')
        with self.assertRaisesRegex(ValueError,'checksum'):load_bank(view).cell('rayleigh15','c16_quality',0)


class StressProtocolTests(unittest.TestCase):
    def test_analytic_fixture_really_depends_on_SNR(self):
        a=synthetic_view(20);b=synthetic_view(10)
        x=a.average('rayleigh20','c16_quality','dev_fit')['values'].mean(0)
        y=b.average('rayleigh10','c16_quality','dev_fit')['values'].mean(0)
        self.assertLess(y[0],x[0]);self.assertLess(y[1],x[1])

    def test_physical_shift_is_stronger_in_low_SNR_fixture(self):
        high=synthetic_view(20);low=synthetic_view(10)
        def drop(bank):
            a,r=bank.contexts
            return bank.average(a,'c16_quality','dev_fit')['values'][:,0].mean()-bank.average(r,'c16_quality','dev_fit')['values'][:,0].mean()
        self.assertGreater(drop(low),drop(high))

    def test_prespecified_profiles_keep_strict_and_relaxed_targets(self):
        from v88_screen import PROFILES
        from run_v88 import parser
        self.assertEqual(parser().parse_args([]).snrs,'20,15,10')
        self.assertEqual(len(PROFILES),6)
        self.assertIn(('P35_A80',35.,.80),PROFILES)
        self.assertIn(('P31_A79',31.,.79),PROFILES)
        self.assertIn(('P28_A70',28.,.70),PROFILES)

    def test_screening_never_reads_confirmation_or_audit_images(self):
        from v88_screen import screen
        bank=synthetic_view(15);roles=[];original=bank.average
        def capture(context,key,role):roles.append(role);return original(context,key,role)
        bank.average=capture
        result=screen(bank,31.,.75)
        self.assertNotIn('confirm',roles);self.assertNotIn('audit',roles)
        self.assertTrue({'dev_fit','dev_check','guard'}<=set(roles))
        self.assertIn('same_R_psnr_loss',result)

    def test_failed_detector_DEV_check_is_not_relabelled_qualified(self):
        from v88_detector import develop
        bank=synthetic_view(15);calls=[]
        def fake(bank,config,role,runs):
            calls.append(role)
            return [dict(scenario='stationary_awgn',missed_changes=0,extra_alarms=0,alarm_count=int(role=='dev_check'),rounds=120,matched_delays=[]),
                dict(scenario='shift',missed_changes=0,extra_alarms=0,alarm_count=1,rounds=160,matched_delays=[2])]
        with patch('v88_detector.run_profile',side_effect=fake):lock=develop(bank,1)
        self.assertFalse(lock['selected'][0]['qualified']);self.assertEqual(calls.count('dev_check'),1)
        self.assertFalse(lock['confirmation_used']);self.assertFalse(lock['audit_used'])

    def test_recovery_is_not_zero_when_no_recovery_observed(self):
        from v88_results import recovery_start
        self.assertIsNone(recovery_start([dict(raw_violation=True)]*20))
        self.assertEqual(recovery_start([dict(raw_violation=True)]*2+[dict(raw_violation=False)]*5),2)

    def test_context_parser_does_not_replace_requested_SNR(self):
        from v88_neural import context_values
        self.assertEqual(context_values('rayleigh15'),('rayleigh',15.))
        self.assertEqual(context_values('awgn10'),('awgn',10.))

    def test_untouched_controller_and_model_files_match_actual_uploaded_V87(self):
        root=Path(__file__).resolve().parents[1]
        expected=read(root/'reference_inputs/frozen_core_sha256.json')
        changed={'lab_gp.py','lab_data.py','v80_policy.py','v85_recovery.py'}
        for name,sha in expected.items():
            if name not in changed:self.assertEqual(file_sha(root/name),sha,name)

    def test_final_archive_can_include_completed_status_instead_of_old_preflight_status(self):
        import zipfile
        from v88_results import collect,diagnostics
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write(dict(args={'synthetic':True},snrs=[],profiles=[]),root/'suite_settings.json')
            write([],root/'case_plan.json');write([],root/'DEV_difficulty.json')
            write(dict(status='preflight_completed'),root/'suite_status.json')
            collect(root,figures=False,archive=False)
            self.assertFalse((root/'v88_diagnostics.zip').exists())
            write(dict(status='completed'),root/'suite_status.json');diagnostics(root)
            with zipfile.ZipFile(root/'v88_diagnostics.zip') as z:
                self.assertEqual(json.loads(z.read('suite_status.json'))['status'],'completed')


if __name__=='__main__':unittest.main()
