"""Resolve the frozen CQI detector without treating identical copies as choices.

Order is explicit file > validated bank-matched bundled reference > equivalent
local V82 locks. Different fallback profiles remain an explicit ambiguity.
No detector is trained or synthesized here; the measurement-bank check remains.
"""
import json
import math
from pathlib import Path


# Defaults of the unchanged v79_detector.PilotDetector. Regression-tested.
DEFAULT_CONFIG=dict(threshold=10.,allowance=1.5,rebase_window=3,cooldown=5,
                    route_confirmations=3,route_confidence=.9)


def effective_profile(lock,bank_fingerprint,pilot_n=16):
    if not isinstance(lock,dict):raise ValueError('Detector lock must be a JSON object')
    if lock.get('bank_fingerprint')!=bank_fingerprint:
        raise ValueError('Detector bank mismatch: expected '+str(bank_fingerprint)+', got '+str(lock.get('bank_fingerprint')))
    rows=lock.get('selected')
    if not isinstance(rows,list):raise ValueError('Detector lock requires selected profiles')
    rows=[row for row in rows if isinstance(row,dict) and type(row.get('pilot_n')) is int and row['pilot_n']==pilot_n]
    if len(rows)!=1:raise ValueError(f'Expected exactly one CQI{pilot_n} profile, found {len(rows)}')
    row=rows[0]
    if type(row.get('qualified')) is not bool:raise ValueError('Detector qualified must be a JSON boolean')
    raw=row.get('config')
    if not isinstance(raw,dict):raise ValueError('Detector config must be an object')
    unknown=set(raw)-set(DEFAULT_CONFIG)
    if unknown:raise ValueError('Unknown detector config keys: '+','.join(sorted(unknown)))
    config=dict(DEFAULT_CONFIG,**raw)
    for key,value in config.items():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Invalid detector numeric setting: '+key)
        if key in ('rebase_window','cooldown','route_confirmations'):
            if int(value)!=value:raise ValueError('Detector setting must be an integer: '+key)
            config[key]=int(value)
        else:config[key]=float(value)
    if config['threshold']<=0 or config['allowance']<=0 or config['rebase_window']<2 or config['cooldown']<0:
        raise ValueError('Invalid detector threshold/allowance/rebase/cooldown')
    if config['route_confirmations']<2 or not .5<config['route_confidence']<1:
        raise ValueError('Invalid observed-route hysteresis')
    return dict(pilot_n=pilot_n,qualified=row['qualified'],config=config)


def _load(path,bank_fingerprint,pilot_n):
    try:
        lock=json.loads(path.read_text(encoding='utf-8-sig'))
        profile=effective_profile(lock,bank_fingerprint,pilot_n)
    except (OSError,ValueError,TypeError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    return lock,profile


def resolve_detector_lock(package_root,bank_fingerprint,requested=None,pilot_n=16):
    root=Path(package_root).resolve()
    if requested is not None:
        path=Path(requested).expanduser().resolve()
        lock,profile=_load(path,bank_fingerprint,pilot_n)
        return path,lock,dict(source='explicit',path=str(path),profile=profile)
    bundled=root/'reference_inputs/v82_detector_lock.json'
    skipped=[]
    if bundled.is_file():
        try:lock,profile=_load(bundled,bank_fingerprint,pilot_n)
        except ValueError as exc:skipped.append(str(exc))
        else:
            # The package's frozen comparator is intentional, even when older
            # DEV directories contain other experiments or copied lock files.
            return bundled,lock,dict(source='bank_matched_bundled_reference',path=str(bundled),profile=profile)
    found=[];seen=set()
    for candidate in sorted((root.parent/'v82/runs').glob('*/detector_lock.json')):
        path=candidate.resolve()
        if path in seen:continue
        seen.add(path)
        try:lock,profile=_load(path,bank_fingerprint,pilot_n)
        except ValueError as exc:skipped.append(str(exc));continue
        found.append((path,lock,profile))
    if not found:
        details='\n'.join(skipped[:6]) or 'No bundled or local V82 lock file was found.'
        raise ValueError(f'No valid bank-matched CQI{pilot_n} detector lock.\n{details}\n'
            'Pass --detector-lock /absolute/path/to/the_matching/detector_lock.json; no automatic detector retuning.')
    groups={}
    for item in found:groups.setdefault(json.dumps(item[2],sort_keys=True),[]).append(item)
    if len(groups)!=1:
        choices='\n'.join(f'  {path}: {json.dumps(profile,sort_keys=True)}' for path,_,profile in found)
        raise ValueError(f'{len(found)} matching files contain {len(groups)} different CQI{pilot_n} profiles.\n'
            f'{choices}\nPass --detector-lock explicitly to freeze the intended profile.')
    path,lock,profile=found[0]
    return path,lock,dict(source='equivalent_local_v82_profiles',path=str(path),profile=profile,
                         equivalent_paths=[str(item[0]) for item in found])
