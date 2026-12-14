#!/usr/bin/env python3
# BPASDC v5 H200 engine. Use run_v5.py for device-safe CLI execution.
# Standard-library-only bootstrap. It must run before importing torch or initializing CUDA.
import argparse,csv,io,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
from contextlib import contextmanager,redirect_stdout,redirect_stderr

def server_parser():
    p=argparse.ArgumentParser(description='BPASDC v4: one Linux H200 GPU, local CIFAR-100, resumable training')
    p.add_argument('--profile',choices=['research','debug'],default='research')
    p.add_argument('--gpu',default='2',help='Physical nvidia-smi index or full GPU UUID; default: index 2')
    p.add_argument('--expected-gpu',default='H200',help='Expected model name substring')
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--data',type=Path,default=Path.home()/'datasets/cifar-100/cifar-100-python.tar.gz')
    p.add_argument('--cache-root',type=Path,default=None)
    p.add_argument('--legacy-root',type=Path,default=None,help='Optional copied v2/tuned directory')
    p.add_argument('--run-name',default=None)
    p.add_argument('--budget',choices=['full','quick'],default='full')
    p.add_argument('--receiver',choices=['pilot_mmse','paper_blind'],default='pilot_mmse')
    p.add_argument('--micro-batch',type=int,default=0)
    p.add_argument('--controller-batch',type=int,default=256)
    p.add_argument('--controller-runs',type=int,default=3)
    p.add_argument('--controller-rounds',type=int,default=80)
    p.add_argument('--test-repeats',type=int,default=3)
    p.add_argument('--test-images',type=int,default=10000)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--cpu-threads',type=int,default=8)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--skip-checks',action='store_true')
    p.add_argument('--no-tta',action='store_true')
    p.add_argument('--no-pilot-context',action='store_true')
    p.add_argument('--known-channel-context',action='store_true')
    p.add_argument('--preview-table',action='store_true')
    p.add_argument('--classifier-batch',type=int,default=512,help='Independent classifier training batch; 0 retains the old micro batch')
    p.add_argument('--classifier-eval-batch',type=int,default=512)
    p.add_argument('--classifier-batch-from-benchmark',action='store_true')
    p.add_argument('--classifier-precision',choices=['bf16','fp32'],default='bf16')
    p.add_argument('--classifier-channels-last',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--classifier-log-steps',type=int,default=20)
    p.add_argument('--prefetch-factor',type=int,default=4)
    p.add_argument('--cudnn-benchmark',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--classifier-benchmark',action='store_true',help='Benchmark private classifier copies and exit; do not update checkpoints')
    p.add_argument('--benchmark-batches',default='256,512,1024')
    p.add_argument('--benchmark-steps',type=int,default=40)
    p.add_argument('--benchmark-warmup',type=int,default=5)
    return p

def resolve_server_paths(args):
    project=args.project_root.expanduser().resolve()
    tag=re.sub(r'[^A-Za-z0-9_-]','_',str(args.gpu))
    name=args.run_name or f'v4_{args.profile}_{args.budget}_{args.receiver}_gpu{tag}'
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name) or '..' in name:
        raise ValueError('--run-name must be a single directory name, not a path.')
    return dict(project=project,root=project/'runs'/name,
                cache=args.cache_root.expanduser().resolve() if args.cache_root else project/'data'/'cifar100',
                legacy=args.legacy_root.expanduser().resolve() if args.legacy_root else project/'legacy_v2'/'tuned')

def query_physical_gpu(selector,run_command=subprocess.run):
    if not (str(selector).isdigit() or re.fullmatch(r'GPU-[A-Za-z0-9-]+',str(selector))):
        raise ValueError('--gpu must be a nvidia-smi index or GPU UUID.')
    command=['nvidia-smi','--id='+str(selector),'--query-gpu=index,uuid,name,memory.total,driver_version',
             '--format=csv,noheader,nounits']
    try:result=run_command(command,check=True,capture_output=True,text=True,timeout=20)
    except (OSError,subprocess.SubprocessError) as error:
        raise RuntimeError('Cannot query the requested GPU with nvidia-smi. Check --gpu and the NVIDIA driver.') from error
    rows=list(csv.reader(io.StringIO(result.stdout.strip())))
    if len(rows)!=1 or len(rows[0])!=5:raise RuntimeError('Expected exactly one physical GPU from nvidia-smi.')
    index,uuid,name,memory,driver=[x.strip() for x in rows[0]]
    if not uuid.startswith('GPU-'):raise RuntimeError('A full physical GPU UUID was not returned; check MIG/container configuration.')
    if str(selector).isdigit() and index!=str(int(selector)):raise RuntimeError('nvidia-smi returned a different physical GPU index.')
    return dict(physical_index=int(index),uuid=uuid,name=name,memory_mib=float(memory),driver_version=driver)

def prepare_server_environment(args,environ=None,run_command=subprocess.run,modules=None,interactive=False):
    environ=os.environ if environ is None else environ;modules=sys.modules if modules is None else modules
    if args.cpu_threads<1 or args.workers<0 or args.micro_batch<0:raise ValueError('Invalid CPU/worker/micro-batch setting.')
    environ.setdefault('OMP_NUM_THREADS',str(args.cpu_threads))
    environ.setdefault('MKL_NUM_THREADS',str(args.cpu_threads))
    environ['PYTHONUNBUFFERED']='1'
    if not interactive:environ['MPLBACKEND']='Agg'
    if args.profile=='debug':
        if 'torch' in modules and environ.get('CUDA_VISIBLE_DEVICES')!='':
            raise RuntimeError('Restart the notebook kernel before switching an already imported torch runtime to CPU debug.')
        environ['CUDA_VISIBLE_DEVICES']=''
        return dict(profile='debug',device='cpu',gpu_selection_skipped=True)
    info=query_physical_gpu(args.gpu,run_command)
    if args.expected_gpu and args.expected_gpu.lower() not in info['name'].lower():
        raise RuntimeError(f"Physical GPU {info['physical_index']} is {info['name']}, expected {args.expected_gpu}.")
    prior=environ.get('CUDA_VISIBLE_DEVICES')
    if prior is not None:
        tokens=[x.strip() for x in prior.split(',') if x.strip()]
        allowed=any((x.isdigit() and int(x)==info['physical_index']) or
                    (x.startswith('GPU-') and info['uuid'].startswith(x)) for x in tokens)
        if not allowed:
            raise RuntimeError(f"Requested GPU {args.gpu} is outside CUDA_VISIBLE_DEVICES={prior!r}. Check the shell/scheduler GPU allocation.")
    if 'torch' in modules and prior!=info['uuid']:
        raise RuntimeError('Restart the notebook kernel: GPU selection must happen before torch is imported.')
    environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    environ['CUDA_VISIBLE_DEVICES']=info['uuid']
    info.update(profile='research',logical_device='cuda:0',previous_visible_devices=prior)
    return info

class OutputTee:
    def __init__(self,*streams):self.streams=streams
    def write(self,s):
        for stream in self.streams:stream.write(s);stream.flush()
        return len(s)
    def flush(self):
        for stream in self.streams:stream.flush()
    def isatty(self):return False
    @property
    def encoding(self):return 'utf-8'

@contextmanager
def server_run_lock(root):
    # Linux flock is released by the kernel, including after process death; stale files do not hold a lock.
    path=Path(root)/'.run.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+',encoding='utf-8') as handle:
        if os.name=='posix':
            import fcntl
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('Another process is writing this run directory: '+str(root))
            handle.seek(0);handle.truncate();handle.write(json.dumps(dict(pid=os.getpid(),started=time.time())));handle.flush()
        try:yield
        finally:
            if os.name=='posix':fcntl.flock(handle,fcntl.LOCK_UN)

@contextmanager
def server_log(root):
    folder=Path(root)/'logs';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(time.strftime('%Y%m%d_%H%M%S')+f'_{os.getpid()}.log')
    with path.open('a',encoding='utf-8',buffering=1) as handle:
        with redirect_stdout(OutputTee(sys.stdout,handle)),redirect_stderr(OutputTee(sys.stderr,handle)):
            print('Log file:',path,flush=True);yield path



import os, sys, json, math, time, random, copy, hashlib, platform
from pathlib import Path
from dataclasses import dataclass, asdict
from contextlib import nullcontext

_v5_fast_parser=server_parser
def server_parser():
    p=_v5_fast_parser()
    p.description='BPASDC v5: asymmetric receiver, H200 training, measured progressive Safe BO'
    p.add_argument('--phase',choices=['all','train','control','evaluate','classifier'],default='all')
    p.add_argument('--encoder-width',type=int,default=384)
    p.add_argument('--encoder-floor',type=float,default=.5)
    p.add_argument('--decoder-width',type=int,default=384)
    p.add_argument('--decoder-policy',choices=['fixed','slimmable'],default='fixed')
    p.add_argument('--decoder-floor',type=float,default=.5)
    p.add_argument('--no-receiver-attention',action='store_true')
    p.add_argument('--effective-batch',type=int,default=256)
    p.add_argument('--cache-transceiver-gpu',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--distillation-weight',type=float,default=.2)
    p.add_argument('--warmup-epochs',type=int,default=None)
    p.add_argument('--joint-epochs',type=int,default=None)
    p.add_argument('--validation-images',type=int,default=640)
    p.add_argument('--min-clean-accuracy',type=float,default=.70)
    p.add_argument('--classifier-checkpoint',type=Path,default=None,help='Optional frozen classifier best.pt; no transceiver weights are imported')
    p.add_argument('--classifier-warmup-epochs',type=int,default=5)
    p.add_argument('--classifier-bn-batches',type=int,default=100)
    p.add_argument('--bo-study',choices=['both','paper','diagnostic'],default='both')
    p.add_argument('--bo-snrs',default='15,20')
    p.add_argument('--bo-channels',default='awgn,rayleigh')
    p.add_argument('--bo-beta',type=float,default=3.2)
    p.add_argument('--bo-length-scale',type=float,default=.25)
    p.add_argument('--bo-seed-repeats',type=int,default=4)
    p.add_argument('--bo-calibration-repeats',type=int,default=3)
    p.add_argument('--bo-diagnostic-target',type=int,default=24)
    p.add_argument('--bo-timing-guard',type=float,default=.15,help='Frozen diagnostic timing allowance as a fraction of validation-anchor UCB')
    p.add_argument('--bo-tag',default='stationary_v1',help='Independent controller experiment name; changing thresholds requires a new tag')
    p.add_argument('--bo-latency-scope',choices=['transceiver_processing','end_to_end'],default='transceiver_processing')
    p.add_argument('--bo-psnr',type=float,default=31.)
    p.add_argument('--bo-accuracy',type=float,default=.79)
    p.add_argument('--bo-delay-ms',type=float,default=5.4)
    p.add_argument('--symbol-rate',type=float,default=1e6,help='Assumed complex channel symbols/s for separately reported airtime')
    p.add_argument('--latency-repeats',type=int,default=12)
    p.add_argument('--latency-warmups',type=int,default=3)
    p.add_argument('--no-animation',action='store_true')
    p.set_defaults(run_name=None,workers=8,controller_batch=512)
    return p


def main():
    args=server_parser().parse_args()
    selection=prepare_server_environment(args)
    # Small exact GP/fantasy matrices are faster without a large BLAS thread pool.
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    import importlib.util,signal
    path=Path(__file__).resolve().parent/'bpasdc_v5_engine.py'
    spec=importlib.util.spec_from_file_location('bpasdc_v5_engine',path)
    engine=importlib.util.module_from_spec(spec);sys.modules[spec.name]=engine;spec.loader.exec_module(engine)
    signal.signal(signal.SIGTERM,engine.request_stop);signal.signal(signal.SIGINT,engine.request_stop)
    try:
        result=engine.run_server(args,selection)
        return 0
    except KeyboardInterrupt:
        print('V5 stopped. Re-run the same command to resume the most recent checkpoint.',file=sys.stderr)
        return 130

if __name__ == '__main__':
    raise SystemExit(main())
