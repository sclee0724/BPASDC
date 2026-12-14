"""Development screening/checking, locked matched confirmation, resumable jobs."""
import collections
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import itertools
import json
from pathlib import Path
import statistics as st
import numpy as np
from v76_io import read,write,fingerprint
from v80_common import immutable,csvout,schedules,context_at,candidates
from v80_bank import BankView,SyntheticRawBank
from v80_detector import EvidenceDetector
from v79_detector import detection_metrics
from v87_trace import run_trace

_VIEW=None
_VIEW_KEY=None


def bank_from_spec(spec):
    global _VIEW,_VIEW_KEY
    key=fingerprint(spec)
    if _VIEW_KEY!=key:
        if spec['synthetic'] and spec.get('fixture_case')=='v88_stress':
            from v88_bank import synthetic_view
            _VIEW=synthetic_view(spec['snr']);_VIEW_KEY=key
            return _VIEW
        if spec['synthetic'] and spec.get('fixture_case'):
            from v84_fixtures import fixture
            _VIEW=fixture(spec['snr'],spec['fixture_case']);_VIEW_KEY=key
            return _VIEW
        if spec['synthetic']:raw=SyntheticRawBank(spec['snr'])
        else:
            from v88_bank import load_bank as FreshBank
            raw=FreshBank(spec['bank'])
            import re
            if raw.spec.get('synthetic_fixture') or raw.spec.get('canonical_test_images_used') is not False:
                raise ValueError('Research bank must contain held-out validation measurements, not a fixture or canonical test bank')
            if not re.fullmatch('[0-9a-f]{64}',raw.selected):
                raise ValueError('Research bank requires a verified neural model digest')
        _VIEW=BankView(raw,spec['snr']);_VIEW_KEY=key
    return _VIEW


def _work(payload):
    bank_spec,job,target,detector_lock=payload
    target=Path(target);summary_path=target/'summary.json'
    if summary_path.exists():return read(summary_path)
    bank=bank_from_spec(bank_spec);audit_before=bank.audit_reads
    trace=run_trace(bank,job,detector_lock,
        checkpoint=lambda state:write(state,target/'partial.json'))
    summary=dict(trace['summary'],trace_id=fingerprint(job)[:16])
    expected=int(job['role']=='confirm' and summary['status']=='completed' and summary['proposal']['action'] is not None)
    if bank.audit_reads-audit_before!=expected:raise RuntimeError('Unexpected audit access count')
    csvout(trace['rows'],target/'rounds.csv')
    if trace['snapshots']:write(trace['snapshots'],target/'posterior_snapshots.json')
    write(summary,summary_path)
    return summary


def execute(bank_spec,jobs,root,protocol,jobs_count=1,detector_lock=None,stop=lambda:False):
    root=Path(root);immutable(root/'protocol.json',protocol)
    results=[];payloads=[]
    for job in jobs:
        target=root/'traces'/fingerprint(job)[:16]
        payloads.append((bank_spec,job,str(target),detector_lock))
    def keep(result):
        results.append(result)
        if len(results)%8==0 or len(results)==len(jobs):
            ordered=sorted(results,key=lambda r:r['trace_id'])
            csvout(ordered,root/'all_results.csv')
            print('V87_STUDY',root.name,len(results),'/',len(jobs),result['status'],flush=True)
    if jobs_count==1:
        for payload in payloads:
            if stop():raise KeyboardInterrupt('Completed traces are resumable; partial trace replays from start')
            keep(_work(payload))
    else:
        # Only bounded read-only jobs are submitted. Each worker owns one trace
        # directory; only the parent writes the shared aggregate CSV.
        with ProcessPoolExecutor(max_workers=jobs_count) as pool:
            it=iter(payloads);pending={}
            for _ in range(min(jobs_count,len(payloads))):
                payload=next(it);pending[pool.submit(_work,payload)]=payload
            while pending:
                done,_=wait(pending,timeout=.5,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future);keep(future.result())
                    if not stop():
                        payload=next(it,None)
                        if payload is not None:pending[pool.submit(_work,payload)]=payload
                if stop() and not pending:raise KeyboardInterrupt('All in-flight traces saved before stopping')
    results.sort(key=lambda r:r['trace_id'])
    csvout(results,root/'all_results.csv')
    return results


def job(candidate,thresholds,schedule,scenario,args,role,seed,replicate,watchdog,pilot_n,method):
    return dict(candidate=candidate,thresholds=thresholds,schedule=schedule,scenario=scenario,
        snr=args.snr,role=role,seed=seed,replicate=replicate,watchdog=watchdog,pilot_n=pilot_n,
        method=method,phase_budget=args.dev_post if role.startswith('dev_') else args.post_rounds,
        record_snapshots=role=='confirm' and replicate==0 and pilot_n==16)

