#!/usr/bin/env python3
"""Separate CUDA process; outer control replay never forks an initialized GPU."""
import argparse,os
from pathlib import Path
from types import SimpleNamespace


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--contexts',required=True);p.add_argument('--gpu',default='0')
    p.add_argument('--data',type=Path,required=True);p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv)
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]=str(a.cpu_threads)
    from v76_io import read,write,file_sha
    from lab_bank import FreshBank
    from device_bootstrap import server_run_lock
    a.reference_bank=a.reference_bank.resolve();a.output=a.output.resolve()
    reference=FreshBank(a.reference_bank)
    expected_code=reference.spec.get('code',{}).get('v76_model.py')
    if expected_code and file_sha(Path(__file__).parent/'v76_model.py')!=expected_code:
        raise ValueError('Frozen model implementation differs from the original measurement bank')
    source=reference.spec['source'];a.source_run=Path(source['source_run'])
    cls=next(Path(k) for k in source['files'] if k.endswith('/classifier/best.pt'))
    a.base_run=cls.parent.parent
    for path,sha in source['files'].items():
        if not Path(path).is_file():raise FileNotFoundError('Frozen source file required: '+path)
        if file_sha(path)!=sha:raise ValueError('Original frozen source changed: '+path)
    if not a.data.exists():raise FileNotFoundError('Existing local CIFAR-100 required: '+str(a.data))
    a.profile='research';a.expected_gpu='H200';a.batch_size=reference.spec['batch_size']
    a.precision=reference.spec['precision'];a.draws=reference.draws
    a.latency_warmups=reference.spec['latency_warmups'];a.latency_repeats=reference.spec['latency_repeats']
    from v88_neural import context_values,preflight,build_bank
    requested=a.contexts.split(',')
    for ctx in requested:context_values(ctx)
    a.snr=context_values(requested[0])[1]
    with server_run_lock(a.output):
        if a.preflight_only:
            result=preflight(a);print('V88_GPU_PREFLIGHT',result['status'],result['hardware'],flush=True)
        else:build_bank(a)
    return 0


if __name__=='__main__':raise SystemExit(main())
