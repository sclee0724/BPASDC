from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model_io import model_path, restore_archive, verify


class ModelRestoreTest(unittest.TestCase):
    def test_restore_both_archives_and_resume_without_rewriting(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            records=[]
            for group in ('selected','initialization'):
                payload=(group+' actual fixture').encode()
                with ZipFile(root/(group+'.zip'),'w') as archive:
                    archive.writestr('source.pt',payload)
                records.append(dict(path=group+'/selected.pt',source_archive_path='source.pt',
                                    archive_group=group,bytes=len(payload),sha256=sha256(payload).hexdigest()))
            manifest=dict(files=records)
            output=root/'prepared'
            self.assertEqual(restore_archive(root/'selected.zip',output,manifest,'selected'),1)
            with self.assertRaises(ValueError):
                verify(output,manifest)
            self.assertEqual(restore_archive(root/'initialization.zip',output,manifest,'initialization'),1)
            self.assertEqual(verify(output,manifest),2)
            before=(output/'selected/selected.pt').stat().st_mtime_ns
            restore_archive(root/'selected.zip',output,manifest,'selected')
            self.assertEqual((output/'selected/selected.pt').stat().st_mtime_ns,before)
            self.assertEqual(json.loads((output/'model_manifest.json').read_text()),manifest)

    def test_corrupt_archive_does_not_replace_a_checkpoint(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            with ZipFile(root/'bad.zip','w') as archive:
                archive.writestr('bad.pt',b'wrong bytes')
            manifest=dict(files=[dict(path='model.pt',source_archive_path='bad.pt',bytes=1,
                                      sha256=sha256(b'x').hexdigest())])
            with self.assertRaises(ValueError):
                restore_archive(root/'bad.zip',root/'out',manifest)
            self.assertFalse((root/'out/model.pt').exists())
            self.assertFalse((root/'out/model.pt.partial').exists())

    def test_paths_stay_within_the_model_directory(self):
        for name in ('../outside.pt','/outside.pt','C:/outside.pt','C:outside.pt','base\\outside.pt',''):
            with self.assertRaises(ValueError):
                model_path(Path('models'),name)


if __name__=='__main__':
    unittest.main()
