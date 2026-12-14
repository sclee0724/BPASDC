import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v84_lock import resolve_detector_lock,effective_profile,DEFAULT_CONFIG


def profile(threshold=14.,qualified=True,**extra):
    return dict(bank_fingerprint='bank-A',selected=[dict(pilot_n=16,qualified=qualified,
        config=dict(threshold=threshold,allowance=1.5,rebase_window=3,cooldown=5,**extra))])


class LockResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'v84';self.root.mkdir()

    def put(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),'utf-8');return path

    def bundle(self,value=None):return self.put(self.root/'reference_inputs/v82_detector_lock.json',profile() if value is None else value)

    def local(self,name,value=None):return self.put(self.root.parent/f'v82/runs/{name}/detector_lock.json',profile() if value is None else value)

    def test_bundle_plus_identical_local_copy_reproduces_and_fixes_user_error(self):
        b=self.bundle();self.local('copy')
        old_matches=[b,*sorted((self.root.parent/'v82/runs').glob('*/detector_lock.json'))]
        self.assertEqual(len(old_matches),2)  # Old len(matches)!=1 rejected this.
        p,data,meta=resolve_detector_lock(self.root,'bank-A')
        self.assertEqual(p,b);self.assertEqual(meta['source'],'bank_matched_bundled_reference')
        self.assertEqual(data,profile())

    def test_bundle_has_documented_priority_over_other_experiments(self):
        b=self.bundle();self.local('different',profile(20.))
        self.assertEqual(resolve_detector_lock(self.root,'bank-A')[0],b)

    def test_explicit_lock_has_priority_over_bundle(self):
        self.bundle();p=self.local('explicit',profile(20.))
        _,data,meta=resolve_detector_lock(self.root,'bank-A',p)
        self.assertEqual(data['selected'][0]['config']['threshold'],20.);self.assertEqual(meta['source'],'explicit')

    def test_explicit_wrong_bank_does_not_fall_back_silently(self):
        self.bundle();other=profile();other['bank_fingerprint']='wrong'
        p=self.local('wrong',other)
        with self.assertRaisesRegex(ValueError,'bank mismatch'):resolve_detector_lock(self.root,'bank-A',p)

    def test_missing_explicit_file_does_not_fall_back(self):
        self.bundle()
        with self.assertRaises(ValueError):resolve_detector_lock(self.root,'bank-A',self.root/'absent.json')

    def test_no_bundle_identical_local_profiles_are_deduplicated(self):
        a=self.local('a');self.local('b')
        p,_,m=resolve_detector_lock(self.root,'bank-A')
        self.assertEqual(p,a);self.assertEqual(len(m['equivalent_paths']),2)

    def test_optional_explicit_defaults_do_not_create_fake_conflict(self):
        self.local('a');self.local('b',profile(route_confirmations=3,route_confidence=.9))
        _,_,m=resolve_detector_lock(self.root,'bank-A');self.assertEqual(len(m['equivalent_paths']),2)

    def test_conflicting_fallback_profiles_are_not_chosen_by_filename(self):
        self.local('a');self.local('b',profile(20.))
        with self.assertRaisesRegex(ValueError,'2 different CQI16 profiles'):resolve_detector_lock(self.root,'bank-A')

    def test_different_qualification_is_a_real_conflict(self):
        self.local('a');self.local('b',profile(qualified=False))
        with self.assertRaisesRegex(ValueError,'different CQI16 profiles'):resolve_detector_lock(self.root,'bank-A')

    def test_wrong_bank_bundle_can_use_valid_local_lock(self):
        bad=profile();bad['bank_fingerprint']='other';self.bundle(bad);p=self.local('right')
        self.assertEqual(resolve_detector_lock(self.root,'bank-A')[0],p)

    def test_wrong_bank_only_gives_detailed_error(self):
        bad=profile();bad['bank_fingerprint']='other';self.bundle(bad)
        with self.assertRaisesRegex(ValueError,'No valid bank-matched CQI16'):resolve_detector_lock(self.root,'bank-A')

    def test_malformed_json_skipped_when_valid_fallback_exists(self):
        p=self.root/'reference_inputs/v82_detector_lock.json';p.parent.mkdir();p.write_text('{broken','utf-8')
        local=self.local('good');self.assertEqual(resolve_detector_lock(self.root,'bank-A')[0],local)

    def test_absent_files_do_not_synthesize_detector(self):
        with self.assertRaisesRegex(ValueError,'No valid bank-matched CQI16'):resolve_detector_lock(self.root,'bank-A')

    def test_missing_and_duplicate_cqi16_are_rejected(self):
        for rows in ([],[profile()['selected'][0]]*2):
            p=profile();p['selected']=rows
            with self.assertRaisesRegex(ValueError,'exactly one CQI16'):effective_profile(p,'bank-A')

    def test_unqualified_detector_is_preserved_for_guard_only_behavior(self):
        self.bundle(profile(qualified=False))
        _,lock,m=resolve_detector_lock(self.root,'bank-A');self.assertFalse(lock['selected'][0]['qualified']);self.assertFalse(m['profile']['qualified'])

    def test_malformed_settings_are_rejected(self):
        for key,value in [('threshold',float('nan')),('threshold',0),('threshold',True),('cooldown',-1),
                          ('rebase_window',2.5),('rebase_window',1),('route_confirmations',1),('route_confidence',1),('unknown',3)]:
            p=profile();p['selected'][0]['config'][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):effective_profile(p,'bank-A')

    def test_qualification_must_be_boolean(self):
        p=profile();p['selected'][0]['qualified']='false'
        with self.assertRaises(ValueError):effective_profile(p,'bank-A')

    def test_defaults_match_unchanged_detector_implementation(self):
        from v79_detector import PilotDetector
        params=inspect.signature(PilotDetector.__init__).parameters
        for key,value in DEFAULT_CONFIG.items():self.assertEqual(params[key].default,value)

    def test_resolution_stable_when_unrelated_local_lock_is_added(self):
        self.bundle();left=resolve_detector_lock(self.root,'bank-A')
        self.local('new',profile(25.));right=resolve_detector_lock(self.root,'bank-A')
        self.assertEqual(left,right)

    def test_real_bank_preflight_branch_handles_bundled_plus_local_lock(self):
        # Exercise the branch missed by synthetic-only end-to-end tests.
        # The bank itself is a clearly labelled in-memory unit fixture; no
        # claim of a new neural measurement is made by this test.
        import run_v84
        from v80_bank import BankView,SyntheticRawBank
        bank=BankView(SyntheticRawBank(),20);bank.sha256='bank-A';bank.kind='unit_fixture_for_real_branch'
        b=self.bundle();self.local('copy')
        bank_dir=self.root.parent/'bank';bank_dir.mkdir();(bank_dir/'manifest.json').write_text('{}','utf-8')
        out=self.root.parent/'run'
        with patch('run_v84.__file__',str(self.root/'run_v84.py')),patch('v80_study.bank_from_spec',return_value=bank),patch('v80_common.code_hashes',return_value={}):
            status=run_v84.main(['--bank',str(bank_dir),'--output',str(out),'--preflight-only'])
            # Giving the same already selected path explicitly is not a
            # protocol change and must not invalidate a successful preflight.
            again=run_v84.main(['--bank',str(bank_dir),'--output',str(out),'--detector-lock',str(b),'--preflight-only'])
        self.assertEqual(status,0)
        self.assertEqual(again,0)
        args=json.loads((out/'settings.json').read_text('utf-8'))['args']
        self.assertEqual(args['gpu'],'0');self.assertEqual(args['detector_lock'],str(b))
        self.assertEqual(json.loads((out/'run_status.json').read_text('utf-8'))['status'],'preflight_completed')

    def test_real_bank_preflight_mismatch_is_not_bypassed(self):
        import run_v84
        from v80_bank import BankView,SyntheticRawBank
        bank=BankView(SyntheticRawBank(),20);bank.sha256='bank-B'
        b=self.bundle();bank_dir=self.root.parent/'bank';bank_dir.mkdir();(bank_dir/'manifest.json').write_text('{}','utf-8')
        out=self.root.parent/'run'
        with patch('run_v84.__file__',str(self.root/'run_v84.py')),patch('v80_study.bank_from_spec',return_value=bank),self.assertRaisesRegex(ValueError,'bank mismatch'):
            run_v84.main(['--bank',str(bank_dir),'--output',str(out),'--detector-lock',str(b),'--preflight-only'])
        self.assertFalse((out/'settings.json').exists())


if __name__=='__main__':unittest.main()
