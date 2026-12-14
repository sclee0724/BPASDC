"""Collect reviewable diagnostics without model weights, raw images, or full logs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def audit(root):
    root=Path(root).resolve();folder=root/'diagnostics';folder.mkdir(exist_ok=True)
    dest=folder/'v75_diagnostics.zip';manifest=[]
    paths=[]
    for p in root.rglob('*'):
        if not p.is_file() or folder in p.parents or p.suffix not in ('.json','.csv','.png','.gif'):continue
        if p.name in ('episode_state.json','calibration_progress.json'):continue
        paths.append(p)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            data=p.read_bytes();name=p.relative_to(root).as_posix();z.writestr(name,data)
            manifest.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        z.writestr('diagnostic_manifest.json',json.dumps(dict(files=manifest,weights_included=False,
            source_run_modified=False,canonical_dataset_included=False),indent=2))
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    print(audit(p.parse_args().run_dir))
