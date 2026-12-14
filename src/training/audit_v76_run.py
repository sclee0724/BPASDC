#!/usr/bin/env python3
"""Read-only run audit/export; no torch, weights, images, or datasets in ZIP."""
import argparse
import json
from pathlib import Path
import zipfile
from v76_io import read,write


def audit(root):
    root = Path(root).resolve()
    episodes = []
    for path in sorted(root.glob('safe_bo/**/summary.json')):
        value = read(path)
        episodes.append(dict(path=path.relative_to(root).as_posix(),**{
            k:value.get(k) for k in ('snr_db','study','run','status','rounds','initial_safe_count',
                'final_safe_count','raw_batch_violation_count','statistically_confirmed_mean_violation_count',
                'safety_target','gp_proposal','recommended_action')}))
    selection_path = root/'transceiver/selection.json'
    summary = dict(run_status=read(root/'run_status.json') if (root/'run_status.json').exists() else None,
        training_selection=read(selection_path) if selection_path.exists() else None,
        episodes=episodes,actual_queries=sum(r.get('rounds') or 0 for r in episodes),
        raw_batch_violation_count=sum(r.get('raw_batch_violation_count') or 0 for r in episodes),
        statistically_confirmed_mean_violation_count=sum(r.get('statistically_confirmed_mean_violation_count') or 0 for r in episodes),
        safety_target=read(root/'settings.json')['args']['safety_target'],
        model_weights_exported=False,datasets_exported=False)
    write(summary,root/'audit_summary.json')
    output = root/'v76_diagnostics.zip'
    temporary = root/'v76_diagnostics.zip.tmp'
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.json','.csv','.png'):
                archive.write(path,path.relative_to(root).as_posix())
        for path in sorted((root/'logs').glob('*.log')):
            with path.open('rb') as handle:
                handle.seek(max(0,path.stat().st_size-128*1024))
                archive.writestr('log_tails/'+path.name,handle.read())
    temporary.replace(output)
    print('V76_AUDIT',json.dumps(summary,ensure_ascii=False),flush=True)
    return output


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    print(audit(p.parse_args().run_dir))

