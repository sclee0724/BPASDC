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
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
import torchvision
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt

@dataclass
class Config:
    profile: str = 'research'       # 'debug': synthetic integration test, not a paper experiment
    protocol: str = 'tuned'         # 'reference': paper-like MSE/uniform sampling; still not author code
    root: str = '/sclee/BPSADC/runs/default'
    implementation_version: str = '2.0-drive-response'
    cifar100_path: str = '/datsets/cifar-100/cifar-100-python.tar.gz'
    cifar_cache_root: str = '/sclee/BPSADC/data/cifar100'
    cache_data_local: bool = False
    extract_archive_if_needed: bool = True
    seed: int = 2026
    max_width: int = 256
    residual: bool = True          # PADC-inspired training extension; reference uses False
    batch: int = 128
    workers: int = 2
    amp: bool = True
    classifier_epochs: int = 500
    classifier_extra_epochs: int = 200
    warmup_epochs: int = 80
    pilot_epochs: int = 20
    main_epochs: int = 800
    extension_epochs: int = 100
    max_extensions: int = 3
    eval_every: int = 10
    val_images: int = 512          # checkpoint selection panel; final test uses all 10,000
    val_repeats: int = 2
    test_repeats: int = 10         # 100 for PADC-style Monte Carlo; record this in reports
    gp_fit_records: int = 192
    gp_cal_records: int = 128
    gp_steps: int = 80
    controller_batch: int = 64
    controller_rounds: int = 80
    controller_runs: int = 5       # 100 for Table IV style repeated runs
    timing_warmups: int = 20
    timing_repeats: int = 200
    timing_rounds: int = 5
    confidence: str = 'observation' # tuned: include likelihood noise; reference: latent
    delay_th: float = 5.4
    accuracy_th: float = .79
    psnr_th: float = 31.
    psnr_tolerance: float = .3
    accuracy_tolerance: float = .01
    seed_c: int = 45              # 45/96 = .46875
    lipschitz: float = 105.
    distill: float = .10          # reconstruction MSE + detached full-width teacher consistency
    grad_clip: float = 1.
    lr: float = 2e-4
    weight_decay: float = 1e-6
    classifier_clean_gate: float = .84
    classifier_mixup: bool = True

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def configure(cfg):
    if cfg.protocol == 'reference':
        cfg.residual = False; cfg.warmup_epochs = cfg.pilot_epochs = 0
        cfg.main_epochs = 600; cfg.max_extensions = 0; cfg.distill = 0.
        cfg.amp = False; cfg.confidence = 'latent'
    if cfg.profile == 'debug':
        cfg.max_width = 24; cfg.batch = 4; cfg.workers = 0; cfg.amp = False
        cfg.classifier_epochs = 1; cfg.classifier_extra_epochs = 0; cfg.warmup_epochs = 1; cfg.pilot_epochs = 1
        cfg.main_epochs = 1; cfg.max_extensions = 0; cfg.eval_every = 1
        cfg.val_images = 4; cfg.val_repeats = cfg.test_repeats = 1
        cfg.gp_fit_records = 12; cfg.gp_cal_records = 8; cfg.gp_steps = 5
        cfg.controller_batch = 4; cfg.controller_rounds = 4; cfg.controller_runs = 1
        cfg.timing_warmups = 1; cfg.timing_repeats = 2; cfg.timing_rounds = 1
    assert cfg.profile in ('research', 'debug') and cfg.protocol in ('tuned', 'reference')
    seed_all(cfg.seed)
    return cfg

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CS = list(range(6, 49))
BENCH_CS = [16, 12, 8, 6]          # 1/6, 1/8, 1/12, 1/16
SNRS = [0., 5., 10., 15., 20.]
CHANNELS = ['awgn', 'rayleigh']
PAPER_PSNR = {
 'awgn': [[29.92,33.18,35.92,38.05,39.60],[28.95,32.05,34.45,36.25,37.55],
          [27.75,30.25,32.36,33.55,33.95],[26.80,29.10,30.80,31.75,32.10]],
 'rayleigh': [[27.29,31.05,33.90,35.55,36.32],[26.40,29.85,32.65,34.10,35.00],
              [25.40,27.95,29.75,31.45,32.70],[24.65,27.10,28.70,30.20,31.20]]}
PAPER_ACC = {
 'awgn': [[.705,.788,.816,.828,.832],[.698,.780,.809,.822,.827],
          [.689,.769,.798,.812,.819],[.677,.755,.784,.801,.809]],
 'rayleigh': [[.696,.779,.809,.821,.826],[.689,.771,.802,.815,.820],
              [.680,.760,.791,.804,.811],[.669,.746,.776,.793,.800]]}

def atomic_save(payload, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp); os.replace(tmp, path)

def safe_load(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)

def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def rng_state():
    state = {'torch': torch.get_rng_state(), 'python': random.getstate(),
             'numpy': [np.random.get_state()[0], np.random.get_state()[1].tolist(),
                       int(np.random.get_state()[2]), int(np.random.get_state()[3]),
                       float(np.random.get_state()[4])]}
    if torch.cuda.is_available(): state['cuda'] = torch.cuda.get_rng_state_all()
    return state

def restore_rng(state):
    torch.set_rng_state(state['torch'].cpu()); random.setstate(state['python'])
    n = state['numpy']; np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    if 'cuda' in state and torch.cuda.is_available(): torch.cuda.set_rng_state_all([t.cpu() for t in state['cuda']])

def mse_each(x, y): return (x.float()-y.float()).square().flatten(1).mean(1)
def psnr_each(x, y): return -10.*torch.log10(mse_each(x,y).clamp_min(1e-12))

def snr_vector(snr, batch, device):
    x = torch.as_tensor(snr, device=device, dtype=torch.float32).flatten()
    if x.numel() == 1: x = x.expand(batch)
    assert x.numel() == batch
    return x

class SlimConv(nn.Module):
    def __init__(self, max_in, max_out, kernel=5, stride=1, transpose=False):
        super().__init__(); self.stride = stride; self.pad = kernel//2; self.transpose = transpose
        shape = (max_in,max_out,kernel,kernel) if transpose else (max_out,max_in,kernel,kernel)
        self.weight = nn.Parameter(torch.empty(shape)); self.bias = nn.Parameter(torch.zeros(max_out))
        nn.init.kaiming_normal_(self.weight, a=.1)
    def forward(self, x, out):
        inc = x.shape[1]
        if self.transpose:
            return F.conv_transpose2d(x, self.weight[:inc,:out], self.bias[:out],
                                     self.stride, self.pad, output_padding=self.stride-1)
        return F.conv2d(x, self.weight[:out,:inc], self.bias[:out], self.stride, self.pad)

class SlimGDN(nn.Module):
    # Positive beta/gamma, full channel mixing; parameters and compute are both sliced.
    # float32 denominator avoids half-precision overflow in squared activations.
    def __init__(self, channels, inverse=False):
        super().__init__(); self.inverse = inverse
        self.beta_raw = nn.Parameter(torch.full((channels,), math.log(math.expm1(1.))))
        g = torch.full((channels,channels), 1e-6); g.diagonal().fill_(.1)
        self.gamma_raw = nn.Parameter(torch.log(torch.expm1(g)))
    def forward(self, x):
        c = x.shape[1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            v = x.float(); beta = F.softplus(self.beta_raw[:c]) + 1e-6
            gamma = F.softplus(self.gamma_raw[:c,:c]).reshape(c,c,1,1)
            norm = torch.sqrt(F.conv2d(v.square(), gamma, beta).clamp_min(1e-6))
            return v*norm if self.inverse else v/norm

class SlimAFB(nn.Module):
    def __init__(self, channels):
        super().__init__(); self.hidden = max(8, channels//4)
        self.w1 = nn.Parameter(torch.empty(self.hidden,channels+1)); self.b1 = nn.Parameter(torch.zeros(self.hidden))
        self.w2 = nn.Parameter(torch.empty(channels,self.hidden)); self.b2 = nn.Parameter(torch.zeros(channels))
        nn.init.xavier_uniform_(self.w1); nn.init.xavier_uniform_(self.w2)
    def forward(self, x, snr):
        c = x.shape[1]; pooled = x.mean((2,3))
        inp = torch.cat([pooled, snr[:,None].to(pooled.dtype)/20.],1)
        w1 = torch.cat([self.w1[:,:c],self.w1[:,-1:]],1)
        gate = torch.sigmoid(F.linear(F.relu(F.linear(inp,w1,self.b1)),self.w2[:c],self.b2[:c]))
        return x*gate[:,:,None,None]

class SlimBlock(nn.Module):
    def __init__(self, max_in, max_out, stride=1, up=False, last=False, residual=False, attention=True):
        super().__init__(); self.last = last; self.residual = residual and not last
        self.conv = SlimConv(max_in,max_out,stride=stride,transpose=up)
        self.norm = SlimGDN(max_out,inverse=up)
        self.alpha = nn.Parameter(torch.full((max_out,),.1))
        self.af = SlimAFB(max_out) if attention else None
        if self.residual: self.skip = SlimConv(max_in,max_out,kernel=1,stride=stride,transpose=up)
    def forward(self, x, out, snr):
        y = self.norm(self.conv(x,out))
        if self.residual: y = (y+self.skip(x,out))/math.sqrt(2.)
        if not self.last: y = F.prelu(y,self.alpha[:out])
        return self.af(y,snr) if self.af is not None else y

def power_normalize(z):
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = z.float(); flat = z.flatten(1); k = flat.shape[1]//2
        assert flat.shape[1]%2 == 0
        return (flat*torch.sqrt(k/flat.square().sum(1,keepdim=True).clamp_min(1e-10))).reshape_as(z)

def wireless_channel(z, snr, channel, noise=None, h=None):
    assert channel in CHANNELS
    z = z.float(); b = z.shape[0]; v = z.flatten(1).reshape(b,-1,2)
    if channel == 'rayleigh':
        if h is None: h = torch.randn(b,1,2,device=z.device)/math.sqrt(2.)
        re,im = v[...,0],v[...,1]; hr,hi = h[...,0],h[...,1]
        v = torch.stack((hr*re-hi*im,hr*im+hi*re),-1)
    sigma = (10.**(-snr_vector(snr,b,z.device)/20.))/math.sqrt(2.)
    if noise is None: noise = torch.randn_like(v)
    return (v+noise*sigma[:,None,None]).reshape_as(z)

def common_channel_draws(batch,c,device,seed):
    # Identical per-image h and maximum-codeword noise bank across paired controller variants.
    # Prefix slicing preserves the same channel noise coordinates even when selected ratios differ.
    generator=torch.Generator(device=device).manual_seed(int(seed))
    h=torch.randn(batch,1,2,device=device,generator=generator)/math.sqrt(2.)
    bank=torch.randn(batch,32*48,2,device=device,generator=generator)
    return bank[:,:32*int(c)].contiguous(),h

class SlimmableJSCC(nn.Module):
    def __init__(self, width=256, residual=True):
        super().__init__(); self.width_max = width; self.residual = residual
        self.shared = SlimBlock(3,16,stride=2,residual=False)
        self.enc = nn.ModuleList([SlimBlock(16,width,stride=2,residual=residual),
            SlimBlock(width,width,residual=residual),SlimBlock(width,width,residual=residual),
            SlimBlock(width,48,last=True,attention=False)])
        self.dec = nn.ModuleList([SlimBlock(48,width,residual=residual),
            SlimBlock(width,width,residual=residual),
            SlimBlock(width,width,stride=2,up=True,residual=residual),
            SlimBlock(width,width,stride=2,up=True,residual=residual)])
        # Stride-1 decoder blocks also use IGDN, independently of spatial upsampling.
        for block in self.dec: block.norm.inverse = True
        self.out = SlimConv(width,3)
    def width(self,c):
        assert int(c)==c and c in CS
        return (int(c)*self.width_max+47)//48
    def features(self,x,snr):
        return self.shared(x,16,snr_vector(snr,len(x),x.device))
    def encode(self,q,c,snr):
        s = snr_vector(snr,len(q),q.device); w = self.width(c); z=q
        for i,block in enumerate(self.enc): z=block(z,int(c) if i==3 else w,s)
        assert z.shape[1:] == (int(c),8,8), 'Only 32x32 CIFAR images are supported.'
        return power_normalize(z)
    def decode(self,z,c,snr):
        s = snr_vector(snr,len(z),z.device); w = self.width(c); y=z
        for block in self.dec: y=block(y,w,s)
        return torch.sigmoid(self.out(y,3))
    def from_features(self,q,c,snr,channel,noise=None,h=None):
        z=self.encode(q,c,snr); return self.decode(wireless_channel(z,snr,channel,noise=noise,h=h),c,snr)
    def forward(self,x,c,snr,channel='awgn',noise=None,h=None):
        return self.from_features(self.features(x,snr),int(c),snr,channel,noise=noise,h=h)

class EMA:
    def __init__(self,model,decay=.999):
        self.decay=decay;self.model=copy.deepcopy(model).eval();self.foreach=True
        for p in self.model.parameters():p.requires_grad_(False)
    @torch.no_grad()
    def update(self,model):
        # Keep the old semantics: EMA parameters, direct-copy all buffers (including BN).
        # Group by device/dtype so integer counters are never mixed with float buffers.
        for target,source,lerp in [(list(self.model.parameters()),list(model.parameters()),True),
                                    (list(self.model.buffers()),list(model.buffers()),False)]:
            groups={}
            for a,b in zip(target,source):
                groups.setdefault((a.device,a.dtype),([],[]));aa,bb=groups[(a.device,a.dtype)]
                aa.append(a);bb.append(b.detach())
            for aa,bb in groups.values():
                if self.foreach and hasattr(torch,'_foreach_lerp_') and hasattr(torch,'_foreach_copy_'):
                    if lerp:torch._foreach_lerp_(aa,bb,1.-self.decay)
                    else:torch._foreach_copy_(aa,bb)
                else:
                    for a,b in zip(aa,bb):
                        if lerp:a.lerp_(b,1.-self.decay)
                        else:a.copy_(b)

def model_fingerprint(model,cfg):
    desc={'class':type(model).__name__,'shapes':{k:list(v.shape) for k,v in model.state_dict().items()},
          'residual':cfg.residual,'protocol':cfg.protocol,'profile':cfg.profile,'seed':cfg.seed}
    return hashlib.sha256(json.dumps(desc,sort_keys=True).encode()).hexdigest()

def training_spec(cfg):
    keys=['implementation_version','profile','protocol','seed','max_width','residual','batch','amp','warmup_epochs','pilot_epochs',
          'main_epochs','extension_epochs','max_extensions','eval_every','val_images','val_repeats',
          'distill','grad_clip','lr','weight_decay','psnr_tolerance']
    return {k:getattr(cfg,k) for k in keys}

def bayes_spec(cfg):
    keys=['implementation_version','profile','protocol','seed','controller_batch','gp_fit_records','gp_cal_records','gp_steps','confidence']
    result={k:getattr(cfg,k) for k in keys}
    result['hardware']=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else platform.processor()+' CPU'
    return result

def model_digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items(): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class ImageSubset(torch.utils.data.Dataset):
    def __init__(self, base, indices, transform): self.base=base; self.indices=list(indices); self.transform=transform
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        x,y=self.base[self.indices[i]]; return self.transform(x),y

def file_md5(path):
    digest=hashlib.md5()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()

def cifar100_file_specs():
    cls=datasets.CIFAR100
    return dict(cls.train_list+cls.test_list+[(cls.meta['filename'],cls.meta['md5'])])

def inspect_cifar_folder(folder):
    report=[]
    for name,expected in cifar100_file_specs().items():
        path=Path(folder)/name
        actual=file_md5(path) if path.is_file() else None
        report.append({'file':name,'exists':path.is_file(),'expected_md5':expected,
                       'actual_md5':actual,'valid':actual==expected})
    return report

def prepare_cifar100(cfg):
    # Read existing local files only; never download, modify the source archive, or extract arbitrary archive paths.
    import tarfile,shutil
    source=Path(cfg.cifar100_path).expanduser();cls=datasets.CIFAR100;base_name=cls.base_folder
    explicit_archive=str(source).lower().endswith(('.tar.gz','.tgz'))
    if explicit_archive:archive=source;folder=source.parent/base_name
    elif source.name==base_name:folder=source;archive=source.parent/cls.filename
    else:folder=source/base_name;archive=source/cls.filename
    if explicit_archive and not archive.is_file():
        raise FileNotFoundError('Local CIFAR archive not found: '+str(archive)+
            '. The configured path is /datsets/... as supplied. If the server uses /datasets/..., pass --data with that exact path.')
    specs=cifar100_file_specs();cache=Path(cfg.cifar_cache_root).expanduser()/base_name
    manifest=dict(source_path=str(source),archive_path=str(archive),download=False,source_untouched=True)
    def valid(path):return all(x['valid'] for x in inspect_cifar_folder(path))
    source_ok=valid(folder)
    # For an explicitly selected archive, verify its identity even when the extraction cache already exists.
    if explicit_archive or (not source_ok and archive.is_file()):
        actual=file_md5(archive)
        if actual!=cls.tgz_md5:raise RuntimeError('Local CIFAR-100 archive MD5 mismatch: '+str(archive))
        manifest.update(archive_md5=actual,archive_expected_md5=cls.tgz_md5)
    if source_ok and (not cfg.cache_data_local or cache.resolve()==folder.resolve()):
        chosen=folder;manifest['source_mode']='local_folder_direct'
    elif valid(cache):
        chosen=cache;manifest['source_mode']='verified_local_cache_reused'
    elif source_ok:
        cache.mkdir(parents=True,exist_ok=True)
        for name,expected in specs.items():
            dest=cache/name;temp=dest.with_suffix('.copying')
            shutil.copyfile(folder/name,temp)
            if file_md5(temp)!=expected:raise RuntimeError('Local CIFAR cache copy failed: '+name)
            os.replace(temp,dest)
        chosen=cache;manifest['source_mode']='local_folder_copied'
    elif archive.is_file() and cfg.extract_archive_if_needed:
        if cache.resolve()==folder.resolve():raise ValueError('Extraction cache must differ from the source data directory.')
        cache.mkdir(parents=True,exist_ok=True)
        with tarfile.open(archive,'r:gz') as tar:
            for name,expected in specs.items():
                member=tar.getmember(base_name+'/'+name)
                if not member.isfile():raise RuntimeError('Expected a regular CIFAR member: '+name)
                dest=cache/name;temp=dest.with_suffix('.extracting')
                with tar.extractfile(member) as src,temp.open('wb') as out:shutil.copyfileobj(src,out)
                if file_md5(temp)!=expected:raise RuntimeError('Extracted CIFAR MD5 mismatch: '+name)
                os.replace(temp,dest)
        chosen=cache;manifest['source_mode']='verified_local_archive_extracted'
    else:
        raise FileNotFoundError('Existing local CIFAR-100 data are missing/corrupt. Set --data to a valid archive or folder. No download was attempted.')
    final=inspect_cifar_folder(chosen)
    if not all(x['valid'] for x in final):raise RuntimeError('Final CIFAR-100 local integrity check failed.')
    manifest.update(used_folder=str(chosen),used_root=str(chosen.parent),validated_files=final)
    write_json(manifest,Path(cfg.root)/'dataset_provenance.json')
    print('Verified local CIFAR-100:',chosen,'| mode:',manifest['source_mode'],'| download=False',flush=True)
    return chosen.parent

def loader(ds,cfg,shuffle=False,batch=None):
    kw=dict(batch_size=batch or cfg.batch,shuffle=shuffle,num_workers=cfg.workers,
            pin_memory=DEVICE.type=='cuda',persistent_workers=cfg.workers>0)
    if cfg.workers:kw['prefetch_factor']=getattr(cfg,'prefetch_factor',4)
    return DataLoader(ds,**kw)

def get_data(cfg):
    if cfg.profile=='debug':
        # Structured, locally generated test tensors. No synthetic number is called a paper result.
        g=torch.Generator().manual_seed(cfg.seed)
        def fake(n):
            x=torch.rand(n,3,8,8,generator=g)
            x=F.interpolate(x,size=32,mode='bilinear',align_corners=False)
            return TensorDataset(x,torch.randint(0,100,(n,),generator=g))
        return dict(train=fake(8),val=fake(8),gp_fit=fake(48),gp_cal=fake(32),test=fake(16),pca=fake(64))
    dataset_root=prepare_cifar100(cfg)
    base=datasets.CIFAR100(str(dataset_root),train=True,download=False)
    test=datasets.CIFAR100(str(dataset_root),train=False,download=False,transform=transforms.ToTensor())
    if len(base)!=50000 or len(test)!=10000:
        raise RuntimeError('Expected the canonical CIFAR-100 50,000/10,000 split.')
    idx=np.random.default_rng(cfg.seed).permutation(50000)
    aug=transforms.Compose([transforms.RandomHorizontalFlip(),transforms.ToTensor()])
    plain=transforms.ToTensor()
    result=dict(train=ImageSubset(base,idx[:45000],aug),val=ImageSubset(base,idx[45000:47500],plain),
        gp_fit=ImageSubset(base,idx[47500:48750],plain),gp_cal=ImageSubset(base,idx[48750:],plain),
        pca=ImageSubset(base,range(50000),plain),test=test)
    classifier_aug=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2,magnitude=9),transforms.ToTensor(),transforms.RandomErasing(p=.25)])
    result['classifier_train']=ImageSubset(base,idx[:45000],classifier_aug)
    write_json({k:list(map(int,v)) for k,v in {
        'train':idx[:45000],'val':idx[45000:47500],'gp_fit':idx[47500:48750],'gp_cal':idx[48750:]}.items()},
        Path(cfg.root)/'split_indices.json')
    return result

class Classifier(nn.Module):
    def __init__(self,debug=False):
        super().__init__()
        if debug:
            self.net=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(8,100))
        else:
            self.net=models.resnet50(weights=None,num_classes=100)
            self.net.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False); self.net.maxpool=nn.Identity()
        self.register_buffer('mean',torch.tensor([.5071,.4867,.4408])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.2675,.2565,.2761])[None,:,None,None])
    def forward(self,x): return self.net((x-self.mean)/self.std)

@torch.inference_mode()
def classifier_accuracy(net,ds,cfg,batches=None):
    # Report validation with FP32 logits, as before. BF16 only affects training.
    net.eval();settings=classifier_runtime(cfg)
    hit=torch.zeros((),device=DEVICE,dtype=torch.long);n=0
    for x,y in (batches if batches is not None else loader(ds,cfg,batch=settings['eval_batch'])):
        x,y=classifier_transfer(x,y,settings)
        hit.add_((net(x).argmax(1)==y).sum());n+=len(y)
    return hit.item()/max(n,1)

def train_classifier(data,cfg):
    settings=classifier_runtime(cfg);net=Classifier(cfg.profile=='debug').to(DEVICE)
    if settings['channels_last']:net=net.to(memory_format=torch.channels_last)
    folder=Path(cfg.root)/'classifier';folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt';best=folder/'best.pt'
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=5e-4,nesterov=True,foreach=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg.classifier_epochs,eta_min=1e-5)
    start=0;best_acc=-1.;ema=EMA(net,decay=.999);reference_batch=cfg.batch
    if checkpoint_exists(last):
        ck=safe_load(last)
        assert ck['epochs']==cfg.classifier_epochs,'Classifier schedule changed.'
        assert ck['extra_epochs']==cfg.classifier_extra_epochs and ck['mixup']==cfg.classifier_mixup,'Classifier configuration changed.'
        net.load_state_dict(ck['model']);ema.model.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['optimizer']);schedule.load_state_dict(ck['scheduler'])
        for group in opt.param_groups:group['foreach']=True
        start=ck['epoch']+1;best_acc=ck['best_acc'];reference_batch=ck.get('ema_reference_batch',cfg.batch)
        restore_rng(ck['rng'])
        print(f'Resume classifier: completed epochs={start}, next epoch={start+1}, checkpoint={last}',flush=True)
        print('Runtime batch/precision may change; existing optimizer LR is retained. This is not a bitwise-identical continuation.',flush=True)
    reference_batch=max(1,reference_batch)
    runtime=dict(settings,ema_reference_batch=reference_batch,workers=cfg.workers,
                 prefetch_factor=getattr(cfg,'prefetch_factor',4),torch=str(torch.__version__),
                 precision='bf16' if settings['amp'] else 'fp32',validation_precision='fp32',
                 resumed_completed_epochs=start,optimizer_lr=opt.param_groups[0]['lr'])
    write_json(runtime,folder/'fast_runtime.json')
    print('H200 classifier runtime:',json.dumps(runtime),flush=True)
    # Reuse this loader across epochs: persistent workers otherwise get recreated each epoch.
    train_loader=loader(data.get('classifier_train',data['train']),cfg,shuffle=True,batch=settings['batch'])
    val_loader=loader(data['val'],cfg,batch=settings['eval_batch'])
    total_budget=cfg.classifier_epochs+cfg.classifier_extra_epochs
    for epoch in range(start,total_budget):
        if epoch>=cfg.classifier_epochs and best_acc>=cfg.classifier_clean_gate:break
        if epoch==cfg.classifier_epochs:
            for group in opt.param_groups:group['lr']=.01
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,cfg.classifier_extra_epochs),eta_min=1e-6)
        net.train();loss_sum=torch.zeros((),device=DEVICE);finite=torch.ones((),device=DEVICE,dtype=torch.bool);n=0
        if DEVICE.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        began=time.perf_counter();interval=began;interval_n=0
        for step,(x,y) in enumerate(train_loader,1):
            x,y=classifier_transfer(x,y,settings)
            # Keep the EMA time constant approximately equal in images after increasing the batch.
            ema.decay=.999**(len(x)/reference_batch)
            loss,ok=classifier_step(net,ema,opt,x,y,cfg,settings)
            loss_sum.add_(loss*len(x));finite.logical_and_(ok);n+=len(x)
            if step%settings['log_steps']==0 or step==len(train_loader):
                mean_loss=(loss_sum/max(n,1)).item()
                if not bool(finite):raise FloatingPointError('Non-finite classifier loss/gradient; latest completed epoch is preserved.')
                now=time.perf_counter()
                peak=torch.cuda.max_memory_allocated()/2**30 if DEVICE.type=='cuda' else 0.
                print(f'classifier progress epoch={epoch+1} step={step}/{len(train_loader)} loss={mean_loss:.4f} '
                      f'images/s={(n-interval_n)/max(now-interval,1e-9):.1f} peak_GiB={peak:.2f}',flush=True)
                interval=now;interval_n=n
        if DEVICE.type=='cuda':torch.cuda.synchronize()
        train_seconds=time.perf_counter()-began;mean_loss=(loss_sum/max(n,1)).item()
        schedule.step();val_began=time.perf_counter();acc=classifier_accuracy(ema.model,data['val'],cfg,batches=val_loader)
        val_seconds=time.perf_counter()-val_began
        if acc>best_acc:
            best_acc=acc;atomic_save({'model':ema.model.state_dict(),'val_accuracy':acc},best)
        atomic_save({'model':net.state_dict(),'ema':ema.model.state_dict(),'optimizer':opt.state_dict(),'scheduler':schedule.state_dict(),
                     'epoch':epoch,'epochs':cfg.classifier_epochs,'extra_epochs':cfg.classifier_extra_epochs,
                     'mixup':cfg.classifier_mixup,'best_acc':best_acc,'rng':rng_state(),
                     'ema_reference_batch':reference_batch,'fast_runtime':runtime},last)
        row=dict(epoch=epoch+1,loss=mean_loss,val_acc=acc,best_acc=best_acc,train_seconds=train_seconds,
                 validation_seconds=val_seconds,images_per_second=n/max(train_seconds,1e-9),
                 batch=settings['batch'],precision=runtime['precision'],lr=opt.param_groups[0]['lr'])
        with (folder/'throughput.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(f'classifier {epoch+1}/{total_budget} loss={mean_loss:.4f} val_acc={acc:.4f} '
              f'train_seconds={train_seconds:.2f} images/s={row["images_per_second"]:.1f} Checkpoint saved: {last}',flush=True)
        if STOP_REQUESTED:raise KeyboardInterrupt('Stopped after saving a completed classifier epoch.')
    net.load_state_dict(safe_load(best)['model']);net.eval()
    for p in net.parameters():p.requires_grad_(False)
    print('Classifier validation accuracy:',best_acc,'; clean-data gate:',cfg.classifier_clean_gate)
    if cfg.profile=='research' and best_acc<cfg.classifier_clean_gate:
        print('CLASSIFIER_GATE_FAIL: accuracy reproduction is not established.')
    return net

def fixed_rng(seed):
    # fork_rng preserves training RNG while making validation channel draws repeatable.
    devices=[torch.cuda.current_device()] if DEVICE.type=='cuda' else []
    return torch.random.fork_rng(devices=devices)

@torch.inference_mode()
def evaluate_grid(model,classifier,ds,cfg,channel,repeats=1,limit=None,cs=None,snrs=None):
    model.eval(); classifier.eval() if classifier is not None else None
    ds=Subset(ds,range(min(limit,len(ds)))) if limit else ds
    rows=[]; cs=cs or BENCH_CS; snrs=snrs or SNRS
    for c in cs:
        for snr in snrs:
            all_p=[]; all_a=[]; repeat_p=[]; repeat_a=[]; total_mse=0.; n=0
            with fixed_rng(cfg.seed):
                torch.manual_seed(cfg.seed+1000*c+int(snr))
                for repeat in range(repeats):
                    first_p=len(all_p); first_a=len(all_a)
                    for x,y in loader(ds,cfg):
                        x=x.to(DEVICE); y=y.to(DEVICE)
                        rec=model(x,c,snr,channel)
                        all_p.extend(psnr_each(x,rec).cpu().tolist())
                        if classifier is not None: all_a.extend((classifier(rec).argmax(1)==y).cpu().tolist())
                        total_mse+=mse_each(x,rec).sum().item(); n+=len(x)
                    repeat_p.append(float(np.mean(all_p[first_p:])))
                    if classifier is not None: repeat_a.append(float(np.mean(all_a[first_a:])))
            i=BENCH_CS.index(c) if c in BENCH_CS else None
            j=SNRS.index(float(snr)) if float(snr) in SNRS else None
            row={'channel':channel,'c':int(c),'ratio':c/96.,'snr_db':float(snr),
                 'mean_image_psnr_db':float(np.mean(all_p)),
                 'pooled_mse_psnr_db':-10*math.log10(max(total_mse/n,1e-12)),
                 'accuracy':float(np.mean(all_a)) if all_a else float('nan'),
                 'psnr_channel_mc_se_db':float(np.std(repeat_p,ddof=1)/math.sqrt(repeats)) if repeats>1 else float('nan'),
                 'accuracy_channel_mc_se':float(np.std(repeat_a,ddof=1)/math.sqrt(repeats)) if repeats>1 and repeat_a else float('nan'),
                 'channel_draws':repeats,'images':len(ds),'profile':cfg.profile}
            if i is not None and j is not None:
                row['paper_psnr_db']=PAPER_PSNR[channel][i][j]
                row['paper_accuracy']=PAPER_ACC[channel][i][j]
                row['psnr_gap_db']=row['mean_image_psnr_db']-row['paper_psnr_db']
                row['accuracy_gap']=row['accuracy']-row['paper_accuracy']
            rows.append(row)
    return pd.DataFrame(rows)

def validation_score(frame):
    # Paper values are targets on the validation split, never labels for a prediction or loss.
    gaps=frame['mean_image_psnr_db'].to_numpy()-frame['paper_psnr_db'].to_numpy()
    return float(np.mean(gaps)-.25*np.maximum(-gaps,0).max())

def timed_call(function,device):
    if device.type=='cuda':
        begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        begin.record(); value=function(); end.record(); end.synchronize()
        return value,float(begin.elapsed_time(end))
    begin=time.perf_counter(); value=function()
    return value,float((time.perf_counter()-begin)*1000.)

@torch.inference_mode()
def single_latency_samples(model,x,c,snr,channel,warmups=0,repeats=None,return_components=False):
    model.eval(); x=x.float()
    with torch.autocast(device_type=x.device.type,enabled=False):
        for _ in range(warmups): model(x[:1],c,snr,channel)
        if x.device.type=='cuda': torch.cuda.synchronize()
        components=[]
        for i in range(repeats or len(x)):
            xi=x[i%len(x):i%len(x)+1]
            q,shared_ms=timed_call(lambda:model.features(xi,snr),x.device)
            z,encoder_ms=timed_call(lambda:model.encode(q,c,snr),x.device)
            # Physical channel simulation is outside T_data = T_sh + T_enc + T_dec.
            received=wireless_channel(z,snr,channel)
            _,decoder_ms=timed_call(lambda:model.decode(received,c,snr),x.device)
            components.append([shared_ms,encoder_ms,decoder_ms])
    parts=np.asarray(components)
    return (parts.sum(1),parts) if return_components else parts.sum(1)

def trimmed_mean(values,fraction=.05):
    v=np.sort(np.asarray(values)); cut=int(len(v)*fraction)
    return float(v[cut:len(v)-cut].mean())

@torch.inference_mode()
def observe_qos(model,classifier,x,y,c,snr,channel,q=None,latency=True,noise=None,h=None):
    model.eval(); classifier.eval(); q=model.features(x,snr) if q is None else q
    rec=model.from_features(q,c,snr,channel,noise=noise,h=h)
    acc=(classifier(rec).argmax(1)==y).float().mean().item()
    psnr=psnr_each(x,rec).mean().item()
    delay=trimmed_mean(single_latency_samples(model,x,c,snr,channel)) if latency else 0.
    return np.array([delay,acc,psnr],dtype=np.float64)

def active_flops(model,c,device=DEVICE):
    # Exact executed convolution MACs, 2 FLOPs/MAC. AFB/GDN/elementwise operations excluded and labelled.
    macs=[0]; hooks=[]
    def count(module,args,output):
        x=args[0]; out=output; k=module.weight.shape[-1]
        if module.transpose:
            macs[0]+=x.shape[0]*x.shape[2]*x.shape[3]*x.shape[1]*out.shape[1]*k*k
        else: macs[0]+=out.shape[0]*out.shape[2]*out.shape[3]*out.shape[1]*x.shape[1]*k*k
    for m in model.modules():
        if isinstance(m,SlimConv): hooks.append(m.register_forward_hook(count))
    try:
        with torch.inference_mode(): model(torch.zeros(1,3,32,32,device=device),c,15.,'awgn')
    finally:
        for hook in hooks: hook.remove()
    return int(2*macs[0])

#@title Drive 체크포인트 — 임시 파일 flush, 이전 세대 보존, 손상 시 이전 세대 복원
def checkpoint_exists(path):
    path=Path(path)
    return path.exists() or path.with_suffix(path.suffix+".prev").exists()

def atomic_save(payload,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    with temp.open("wb") as f:
        torch.save(payload,f); f.flush()
        try: os.fsync(f.fileno())
        except OSError: pass  # some mounted filesystems do not support fsync
    if path.exists(): os.replace(path,path.with_suffix(path.suffix+".prev"))
    os.replace(temp,path)
    if path.stat().st_size==0: raise IOError("Empty checkpoint: "+str(path))

def safe_load(path,device="cpu"):
    path=Path(path)
    try: return torch.load(path,map_location=device,weights_only=True)
    except Exception:
        previous=path.with_suffix(path.suffix+".prev")
        if not previous.exists(): raise
        print("Checkpoint fallback to previous saved generation:",previous)
        return torch.load(previous,map_location=device,weights_only=True)

# v3 extensions. Legacy definitions above are retained only for importing v2 checkpoints.
@dataclass
class V3Config(Config):
    implementation_version: str = '3.0-calibrated-controller'
    mode: str = 'robust_train'       # robust_train | repair_v2
    legacy_root: str = '/sclee/BPSADC/legacy_v2/tuned'
    receiver: str = 'pilot_mmse'     # explicit engineering extension; paper_blind is available
    width_policy: str = 'sqrt'      # linear is the paper's width law
    pilot_symbols: int = 16
    effective_batch: int = 128
    warmup_epochs: int = 30
    joint_epochs: int = 400
    semantic_epochs: int = 100
    semantic_weight: float = .0003
    checkpoint_minutes: float = 15.
    val_images: int = 256
    eval_every: int = 10
    fit_panels: int = 4             # 2 channels x 4 SNR x 8 rates x 4 batches = 256 observations
    cal_panels: int = 3
    gp_steps: int = 60
    gp_pc: int = 3
    beta_min: float = 2.
    qos_mode: str = 'calibrated'    # calibrated | paper | manual
    controller_runs: int = 3
    controller_rounds: int = 80
    oracle_every: int = 10
    final_test_images: int = 10000
    test_repeats: int = 3
    full_table_ii: bool = False
    known_channel_context: bool = True  # declared operating mode, not the hidden channel coefficient h
    control_budget_ms: float = 0.   # measured on a copied GP, frozen before test
    controller_cs: tuple = (12,16,20,24,28,32,40,48)
    calibration_snrs: tuple = (5.,10.,15.,20.)
    scope: str = 'practical calibrated extension; not an exact paper reproduction'

def configure_v3(cfg):
    assert cfg.mode in ('robust_train','repair_v2')
    assert cfg.receiver in ('paper_blind','pilot_mmse')
    assert cfg.width_policy in ('linear','sqrt') and cfg.qos_mode in ('calibrated','paper','manual')
    if cfg.receiver=='pilot_mmse': assert cfg.pilot_symbols>=1
    cfg.controller_cs=tuple(sorted(set(map(int,cfg.controller_cs))))
    assert all(c in CS for c in cfg.controller_cs) and cfg.controller_cs[-1]==48
    cfg.protocol='v3'; cfg.classifier_extra_epochs=200
    if cfg.profile=='debug':
        cfg.max_width=16; cfg.batch=4; cfg.effective_batch=4; cfg.workers=0; cfg.amp=False
        cfg.warmup_epochs=cfg.joint_epochs=cfg.semantic_epochs=1
        cfg.classifier_epochs=1; cfg.classifier_extra_epochs=0; cfg.eval_every=1
        cfg.val_images=4; cfg.val_repeats=1; cfg.fit_panels=1; cfg.cal_panels=1
        cfg.gp_steps=3; cfg.controller_batch=4; cfg.controller_rounds=8; cfg.controller_runs=1
        cfg.controller_cs=(12,24,48); cfg.calibration_snrs=(10.,20.)
        cfg.oracle_every=4; cfg.final_test_images=8; cfg.test_repeats=1
        cfg.timing_repeats=2; cfg.timing_rounds=1; cfg.timing_warmups=1
    elif cfg.profile=='research':
        if DEVICE.type!='cuda': raise RuntimeError('research requires a GPU runtime; use debug for CPU checks.')
        vram=torch.cuda.get_device_properties(0).total_memory/2**30
        if cfg.batch==0: cfg.batch=32 if vram<20 else (64 if vram<40 else 128)
        cfg.timing_repeats=40; cfg.timing_rounds=3
    else: raise ValueError('profile must be research or debug')
    cfg.batch=max(1,cfg.batch); seed_all(cfg.seed)
    assert cfg.controller_runs>0 and cfg.controller_rounds>=4 and cfg.controller_batch>=2
    assert cfg.test_repeats>=1 and cfg.final_test_images>=1 and cfg.fit_panels>=1 and cfg.cal_panels>=1
    return cfg

class RefinedSlimBlock(SlimBlock):
    # The old first convolution remains loadable. The new 3x3 residual branch starts at zero.
    # This is an explicitly specified two-convolution extension, not a claim of author RCB code.
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        channels=len(self.alpha)
        self.refine=SlimConv(channels,channels,kernel=3)
        nn.init.zeros_(self.refine.weight)
        self.refine_norm=SlimGDN(channels,inverse=self.norm.inverse)
    def forward(self,x,out,snr):
        y=super().forward(x,out,snr)
        return y+.1*self.refine_norm(self.refine(F.prelu(y,self.alpha[:out]),out))

def radio_draws(batch,c,device,seed,pilots=16):
    g=torch.Generator(device=device).manual_seed(int(seed))
    h=torch.randn(batch,1,2,device=device,generator=g)/math.sqrt(2.)
    noise=torch.randn(batch,32*48,2,device=device,generator=g)[:,:32*int(c)].contiguous()
    pn=torch.randn(batch,pilots,2,device=device,generator=g)
    return noise,h,pn

def receive_with_pilots(z,snr,channel,pilot_symbols,noise=None,h=None,pilot_noise=None):
    # P pilots of unit energy (1+0j) share the SAME slow-fading coefficient as the data.
    # The estimator and MMSE equalizer use received pilots only, never the true h.
    b=len(z); s=snr_vector(snr,b,z.device); n0=10.**(-s/10.)
    if h is None: h=torch.randn(b,1,2,device=z.device)/math.sqrt(2.)
    physical_h=h if channel=='rayleigh' else torch.stack([torch.ones(b,1,device=z.device),torch.zeros(b,1,device=z.device)],-1)
    if pilot_noise is None: pilot_noise=torch.randn(b,pilot_symbols,2,device=z.device)
    received_pilot=physical_h+pilot_noise*torch.sqrt(n0/2.)[:,None,None]
    estimate=received_pilot.mean(1,keepdim=True)
    y=wireless_channel(z,s,channel,noise=noise,h=physical_h).flatten(1).reshape(b,-1,2)
    a,bh=estimate[...,0],estimate[...,1]
    den=(a.square()+bh.square()+n0[:,None]).clamp_min(1e-7)
    eq=torch.stack([(a*y[...,0]+bh*y[...,1])/den,(a*y[...,1]-bh*y[...,0])/den],-1)
    # Decoder AFB receives estimated effective SNR; encoder AFB has nominal SNR only.
    estimated_snr=(s+10.*torch.log10(estimate.square().sum(-1).flatten().clamp_min(1e-5))).clamp(-15.,30.)
    return eq.reshape_as(z),estimated_snr,estimate

class RobustSlimmableJSCC(SlimmableJSCC):
    def __init__(self,cfg):
        super().__init__(cfg.max_width,True)
        self.width_policy=cfg.width_policy; self.receiver=cfg.receiver; self.pilot_symbols=cfg.pilot_symbols
        self.enc=nn.ModuleList([RefinedSlimBlock(16,cfg.max_width,stride=2,residual=True),
            RefinedSlimBlock(cfg.max_width,cfg.max_width,residual=True),
            RefinedSlimBlock(cfg.max_width,cfg.max_width,residual=True),
            SlimBlock(cfg.max_width,48,last=True,attention=False)])
        self.dec=nn.ModuleList([RefinedSlimBlock(48,cfg.max_width,residual=True),
            RefinedSlimBlock(cfg.max_width,cfg.max_width,residual=True),
            RefinedSlimBlock(cfg.max_width,cfg.max_width,stride=2,up=True,residual=True),
            RefinedSlimBlock(cfg.max_width,cfg.max_width,stride=2,up=True,residual=True)])
        for block in self.dec:
            block.norm.inverse=True; block.refine_norm.inverse=True
    def width(self,c):
        assert int(c)==c and c in CS
        return int(math.ceil(self.width_max*((c/48.)**(.5 if self.width_policy=='sqrt' else 1.))))
    def from_features(self,q,c,snr,channel,noise=None,h=None,pilot_noise=None):
        z=self.encode(q,c,snr)
        if self.receiver=='pilot_mmse':
            z,decoder_snr,_=receive_with_pilots(z,snr,channel,self.pilot_symbols,noise,h,pilot_noise)
        else: z=wireless_channel(z,snr,channel,noise,h); decoder_snr=snr
        return self.decode(z,c,decoder_snr)
    def forward(self,x,c,snr,channel='awgn',noise=None,h=None,pilot_noise=None):
        return self.from_features(self.features(x,snr),int(c),snr,channel,noise,h,pilot_noise)

def transmitted_ratio(model,c):
    p=model.pilot_symbols if getattr(model,'receiver','paper_blind')=='pilot_mmse' else 0
    return (32*int(c)+p)/3072.

def v3_spec(cfg):
    # Evaluation QoS/runs can change without invalidating trained weights. Training settings cannot.
    keys=['implementation_version','profile','mode','max_width','receiver','pilot_symbols','width_policy',
          'effective_batch','warmup_epochs','joint_epochs','semantic_epochs','semantic_weight','seed','lr','weight_decay',
          'val_images','eval_every','legacy_root']
    return {k:getattr(cfg,k) for k in keys}

def cpu_state(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def import_classifier(data,cfg):
    source=Path(cfg.legacy_root)/'classifier'/'best.pt'
    if cfg.profile=='research' and checkpoint_exists(source):
        net=Classifier(False).to(DEVICE); ck=safe_load(source)
        net.load_state_dict(ck['model'],strict=True)
        print('Reused v2 classifier:',source)
    else:
        print('No compatible v2 classifier found; train a classifier in the v3 project.')
        net=train_classifier(data,cfg)
    net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net

def import_legacy(cfg,channel):
    path=Path(cfg.legacy_root)/channel/'selected_transceiver.pt'
    if not checkpoint_exists(path): raise FileNotFoundError(str(path)+' — finish v2 or choose robust_train.')
    ck=safe_load(path); spec=ck.get('training_config',{})
    net=SlimmableJSCC(spec.get('max_width',256),spec.get('residual',True)).to(DEVICE)
    net.load_state_dict(ck['model'],strict=True); return net.eval(),path

def training_plain_data(data):
    ds=data['train']
    if isinstance(ds,ImageSubset): return ImageSubset(ds.base,ds.indices,transforms.ToTensor())
    return ds

def epoch_loader(ds,cfg,epoch,cursor):
    order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(cfg.seed+epoch*1009)).tolist()
    # A private generator prevents DataLoader iterator construction from consuming training RNG on resume.
    return DataLoader(Subset(ds,order[cursor:]),batch_size=cfg.effective_batch,shuffle=False,
        num_workers=cfg.workers,pin_memory=DEVICE.type=='cuda',persistent_workers=False,
        generator=torch.Generator().manual_seed(cfg.seed+epoch*17))

@torch.inference_mode()
def training_panel(model,classifier,data,cfg,stage):
    cs=[48] if stage=='warmup' else [6,12,16,32,48]
    if cfg.profile=='debug': cs=[12,48]
    values=[]
    for ch in CHANNELS:
        f=evaluate_grid(model,classifier,data['val'],cfg,ch,1,cfg.val_images,cs=cs,snrs=[10.,20.])
        values.append(f)
    frame=pd.concat(values,ignore_index=True)
    # Fixed stage-specific panel; no paper target is a training label or checkpoint score.
    score=float(frame.mean_image_psnr_db.mean()+2.*frame.accuracy.mean())
    return score,frame

def optimization_update(model,ema,opt,scaler,x,y,cfg,classifier,stage):
    model.train(); opt.zero_grad(set_to_none=True)
    ch=random.choice(CHANNELS)
    # Full + smallest + rotating benchmark + operating rate. No progressive gate hides small widths.
    choices=[48] if stage=='warmup' else list(dict.fromkeys([48,6,random.choice(BENCH_CS),random.choice(cfg.controller_cs)]))
    snr=torch.rand(len(x))*20.
    use_amp=cfg.amp and DEVICE.type=='cuda'
    dtype=torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    losses=[]
    for start in range(0,len(x),cfg.batch):
        xi=x[start:start+cfg.batch].to(DEVICE); yi=y[start:start+cfg.batch].to(DEVICE)
        si=snr[start:start+len(xi)].to(DEVICE)
        # Horizontal flips are applied here, so augmentation RNG is in the saved main-process state.
        flip=torch.rand(len(xi),device=DEVICE)<.5
        xi=torch.where(flip[:,None,None,None],xi.flip(-1),xi)
        clean_logits=None
        if stage=='semantic' and cfg.semantic_weight>0:
            with torch.no_grad(): clean_logits=classifier(xi[:8]).detach()
        for c in choices:
            with torch.autocast(device_type=DEVICE.type,dtype=dtype,enabled=use_amp):
                rec=model(xi,c,si,ch)
                loss=F.mse_loss(rec.float(),xi)
                if clean_logits is not None:
                    logits=classifier(rec[:8].float())
                    semantic=.5*F.cross_entropy(logits,yi[:8])+.5*F.kl_div(
                        F.log_softmax(logits/2.,dim=1),F.softmax(clean_logits/2.,dim=1),reduction='batchmean')*4.
                    loss=loss+cfg.semantic_weight*semantic
                loss=loss*(len(xi)/len(x))/len(choices)
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite reconstruction loss')
            scaler.scale(loss).backward(); losses.append(loss.item())
    scaler.unscale_(opt)
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not scaler.is_enabled())
    stepped=bool(torch.isfinite(grad))
    if stepped:
        scaler.step(opt); scaler.update(); ema.update(model)
    elif scaler.is_enabled(): scaler.update(new_scale=max(1.,scaler.get_scale()/2.))
    else: raise FloatingPointError('Non-finite gradients')
    return sum(losses),stepped

def train_robust(data,classifier,cfg,stop_after_updates=None):
    model=RobustSlimmableJSCC(cfg).to(DEVICE)
    folder=Path(cfg.root)/'transceiver'; folder.mkdir(parents=True,exist_ok=True)
    selected=folder/'selected.pt'; spec=v3_spec(cfg)
    if checkpoint_exists(selected):
        ck=safe_load(selected); assert ck['spec']==spec,'Training settings changed: use a new PROJECT_NAME.'
        model.load_state_dict(ck['model']); print('Reused selected v3 model:',selected); return model.eval()
    if cfg.profile=='research':
        path=Path(cfg.legacy_root)/'awgn'/'selected_transceiver.pt'
        if checkpoint_exists(path):
            legacy,_=import_legacy(cfg,'awgn'); incoming=legacy.state_dict(); current=model.state_dict()
            valid={k:v for k,v in incoming.items() if k in current and current[k].shape==v.shape}
            model.load_state_dict(valid,strict=False)
            write_json({'path':str(path),'copied_tensors':len(valid),'total_tensors':len(current),
                'exact_resume':False,'reason':'new width law, residual refinements and channel training'},folder/'initialization.json')
            del legacy; print('Warm start from v2 (initialization, not continuation):',len(valid),'tensors')
    schedule=[('warmup',cfg.warmup_epochs,cfg.lr),('joint',cfg.joint_epochs,cfg.lr),('semantic',cfg.semantic_epochs,5e-5)]
    ds=training_plain_data(data); completed_updates=0
    for stage,epochs,lr in schedule:
        if epochs<=0: continue
        stage_dir=folder/stage; stage_dir.mkdir(exist_ok=True)
        last=stage_dir/'last.pt'; best=stage_dir/'best.pt'
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg.weight_decay)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(epochs,1),eta_min=1e-6)
        scaler=torch.amp.GradScaler('cuda',enabled=cfg.amp and DEVICE.type=='cuda' and not torch.cuda.is_bf16_supported())
        ema=EMA(model,.995); epoch=cursor=0; total_loss=0.; best_score=-float('inf'); steps=0
        if checkpoint_exists(last):
            ck=safe_load(last); assert ck['spec']==spec,'Checkpoint settings changed; use a new project.'
            model.load_state_dict(ck['model']); ema.model.load_state_dict(ck['ema'])
            opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
            epoch=ck['epoch']; cursor=ck['cursor']; total_loss=ck['total_loss']; best_score=ck['best_score']; steps=ck['steps']
            restore_rng(ck['rng']); print('Resume:',stage,'epoch',epoch+1,'images already done',cursor)
        def save_progress():
            # A completed optimizer update is the smallest restart unit. No partial gradients are saved.
            atomic_save(dict(model=cpu_state(model),ema=cpu_state(ema.model),optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,cursor=cursor,
                total_loss=total_loss,best_score=best_score,steps=steps,rng=rng_state(),spec=spec),last)
            print('Checkpoint saved:',last,'| epoch',epoch+1,'cursor',cursor,flush=True)
        saved_at=time.monotonic()
        while epoch<epochs:
            tick=time.monotonic()
            for x,y in epoch_loader(ds,cfg,epoch,cursor):
                loss,stepped=optimization_update(model,ema,opt,scaler,x,y,cfg,classifier,stage)
                total_loss+=loss*len(x); cursor+=len(x); steps+=int(stepped); completed_updates+=1
                if time.monotonic()-saved_at>=cfg.checkpoint_minutes*60:
                    save_progress(); saved_at=time.monotonic()
                if stop_after_updates is not None and completed_updates>=stop_after_updates:
                    save_progress(); raise InterruptedError('Deliberate checkpoint-resume test')
            sched.step()
            if epoch==0 or (epoch+1)%cfg.eval_every==0 or epoch+1==epochs:
                score,frame=training_panel(ema.model,classifier,data,cfg,stage)
                frame.to_csv(stage_dir/f'validation_{epoch+1:04}.csv',index=False)
                if score>best_score:
                    best_score=score; atomic_save(dict(model=cpu_state(ema.model),score=score,spec=spec),best)
            row=dict(stage=stage,epoch=epoch+1,loss=total_loss/max(cursor,1),lr=sched.get_last_lr()[0],
                score=best_score,seconds=time.monotonic()-tick,optimizer_steps=steps)
            with (stage_dir/'history.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
            print(row,flush=True); epoch+=1; cursor=0; total_loss=0.; save_progress(); saved_at=time.monotonic()
        model.load_state_dict(safe_load(best)['model'])
    model.eval(); atomic_save(dict(model=cpu_state(model),spec=spec,digest=model_digest(model)),selected)
    return model

class CalibratedContext:
    @staticmethod
    def descriptor(q):
        return torch.cat([q.float().mean((0,2,3)),q.float().std((0,2,3),unbiased=False)]).cpu().numpy()
    def fit(self,records,pc=3,known_channel=True):
        self.pc=pc; self.known_channel=known_channel
        a=np.asarray([r['desc'] for r in records],dtype=np.float64)
        self.dm=a.mean(0); self.ds=a.std(0).clip(1e-5)
        z=(a-self.dm)/self.ds; _,sv,vh=np.linalg.svd(z,full_matrices=False)
        self.proj=vh[:pc].T.copy(); self.explained=float((sv[:pc]**2).sum()/max((sv**2).sum(),1e-12))
        raw=self.raw(records); self.xm=raw.mean(0); self.xs=raw.std(0).clip(.1)
        return self
    def raw(self,records):
        pc=((np.asarray([r['desc'] for r in records])-self.dm)/self.ds)@self.proj
        tail=[[r['snr']/10.,r['c']/48.]+([float(r['channel']=='rayleigh')] if self.known_channel else []) for r in records]
        return np.c_[pc,np.asarray(tail)]
    def transform(self,records): return (self.raw(records)-self.xm)/self.xs
    def queries(self,desc,snr,channel,cs):
        return self.transform([dict(desc=desc,snr=snr,channel=channel,c=c) for c in cs])
    def state(self):
        return {k:torch.tensor(v.copy()) if isinstance(v,np.ndarray) else v for k,v in self.__dict__.items()}
    @classmethod
    def from_state(cls,state):
        obj=cls()
        for k,v in state.items(): setattr(obj,k,v.numpy() if isinstance(v,torch.Tensor) else v)
        return obj

class MeasuredGP(nn.Module):
    # Three independent output GPs, shared ARD length scales; physical output order: PSNR, accuracy, ms.
    # Mean/scale and heteroscedastic noise come only from offline measurements. Exact CPU float64 inference.
    def __init__(self,X,Y,noise):
        super().__init__()
        self.X0=torch.as_tensor(X,dtype=torch.float64).clone()
        y=torch.as_tensor(Y,dtype=torch.float64); v=torch.as_tensor(noise,dtype=torch.float64)
        self.ym=y.mean(0); self.ys=y.std(0).clamp_min(torch.tensor([.5,.03,.05],dtype=torch.float64))
        self.Y0=(y-self.ym)/self.ys; self.V0=v/self.ys.square()
        lengths=torch.ones(self.X0.shape[1],dtype=torch.float64); lengths[:min(3,len(lengths))]=4.
        self.log_length=nn.Parameter(lengths.log())
        self.log_amp=nn.Parameter(torch.zeros(3,dtype=torch.float64))
        self.log_nugget=nn.Parameter(torch.full((3,),-7.,dtype=torch.float64))
        self.reset()
    def kernel(self,a,b):
        r=(((a[:,None]-b[None,:])/self.log_length.exp()).square().sum(-1)+1e-20).sqrt()
        t=math.sqrt(5.)*r
        return (1.+t+t.square()/3.)*torch.exp(-t)
    @staticmethod
    def chol(k):
        eye=torch.eye(k.shape[-1],dtype=torch.float64)
        for jitter in (1e-8,1e-7,1e-6,1e-5,1e-4,.001):
            out,info=torch.linalg.cholesky_ex(k+jitter*eye)
            if not info.any(): return out
        raise RuntimeError('GP factorization failed: check duplicate points and measurement variances.')
    def reset(self):
        self.X=self.X0.clone(); self.Y=self.Y0.clone(); self.V=self.V0.clone(); self.cache=None
    def matrices(self):
        k=self.kernel(self.X,self.X)
        K=self.log_amp.exp()[:,None,None]*k[None]+torch.diag_embed(self.V.T+self.log_nugget.exp()[:,None])
        L=self.chol(K); alpha=torch.cholesky_solve(self.Y.T[:,:,None],L)
        return L,alpha
    def fit(self,steps=60):
        opt=torch.optim.Adam(self.parameters(),lr=.04)
        for _ in range(steps):
            opt.zero_grad(); L,a=self.matrices()
            loss=.5*(self.Y.T[:,:,None]*a).sum()+L.diagonal(dim1=-2,dim2=-1).log().sum()
            loss=loss/len(self.X)+.002*self.log_length.square().sum()+.002*self.log_nugget.square().sum()
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite GP likelihood')
            loss.backward(); opt.step()
            with torch.no_grad():
                self.log_length.clamp_(math.log(.3),math.log(30.)); self.log_amp.clamp_(-4.,4.)
                self.log_nugget.clamp_(-10.,0.)
        self.cache=None
        for p in self.parameters(): p.requires_grad_(False)
        return self
    @torch.no_grad()
    def predict(self,X):
        q=torch.as_tensor(X,dtype=torch.float64)
        if self.cache is None: self.cache=self.matrices()
        L,a=self.cache
        k=self.log_amp.exp()[:,None,None]*self.kernel(self.X,q)[None]
        mu=(k.transpose(1,2)@a).squeeze(-1).T
        solved=torch.linalg.solve_triangular(L,k,upper=False)
        var=(self.log_amp.exp()[:,None]-solved.square().sum(1)).clamp_min(1e-9).T
        return (mu*self.ys+self.ym).numpy(),(var*self.ys.square()).numpy()
    def append(self,x,y,noise):
        self.X=torch.cat([self.X,torch.as_tensor(x,dtype=torch.float64).reshape(1,-1)])
        self.Y=torch.cat([self.Y,(torch.as_tensor(y,dtype=torch.float64).reshape(1,3)-self.ym)/self.ys])
        self.V=torch.cat([self.V,torch.as_tensor(noise,dtype=torch.float64).reshape(1,3)/self.ys.square()])
        self.cache=None
    def state(self):
        return dict(X=self.X0,Y=self.Y0*self.ys+self.ym,noise=self.V0*self.ys.square(),params=self.state_dict())
    @classmethod
    def from_state(cls,s):
        obj=cls(s['X'],s['Y'],s['noise']); obj.load_state_dict(s['params'])
        for p in obj.parameters(): p.requires_grad_(False)
        return obj

@torch.inference_mode()
def measured_qos(model,classifier,x,y,c,snr,channel,profile,seed,q=None):
    model.eval(); classifier.eval()
    q=model.features(x,snr) if q is None else q
    n,h,pn=radio_draws(len(x),c,x.device,seed,getattr(model,'pilot_symbols',16))
    if isinstance(model,RobustSlimmableJSCC): rec=model.from_features(q,c,snr,channel,n,h,pn)
    else: rec=model.from_features(q,c,snr,channel,n,h)
    p=psnr_each(x,rec); correct=(classifier(rec).argmax(1)==y).float()
    rate=profile[str(int(c))]
    result=np.array([p.mean().item(),correct.mean().item(),rate['mean_ms']],dtype=np.float64)
    noise=np.array([max(p.var(unbiased=False).item()/len(x),.03**2),
        max(correct.mean().item()*(1-correct.mean().item())/len(x),.25/len(x)**2),
        max(rate['std_ms']**2/len(x),.005**2)],dtype=np.float64)
    return result,noise

@torch.inference_mode()
def profile_v3(model,data,cfg):
    # Component timers exclude simulated propagation/noise. Receiver includes pilot estimation/equalization.
    x=next(iter(loader(data['val'],cfg,batch=4)))[0].to(DEVICE).float(); table={}
    for c in cfg.controller_cs:
        values=[]
        for _ in range(cfg.timing_warmups): model(x[:1],c,15.,'rayleigh')
        for _ in range(cfg.timing_rounds*cfg.timing_repeats):
            q,sh=timed_call(lambda:model.features(x[:1],15.),DEVICE)
            z,en=timed_call(lambda:model.encode(q,c,15.),DEVICE)
            n,h,pn=radio_draws(1,c,DEVICE,123,getattr(model,'pilot_symbols',16))
            received=wireless_channel(z,15.,'rayleigh',n,h)
            if getattr(model,'receiver','paper_blind')=='pilot_mmse':
                pilot=h+pn*math.sqrt(10.**(-15./10.)/2.)
                def rx():
                    estimate=pilot.mean(1,keepdim=True); a,b=estimate[...,0],estimate[...,1]
                    v=received.flatten(1).reshape(1,-1,2); den=a.square()+b.square()+10.**(-15./10.)
                    eq=torch.stack([(a*v[...,0]+b*v[...,1])/den,(a*v[...,1]-b*v[...,0])/den],-1)
                    s=(15.+10.*torch.log10(estimate.square().sum(-1).flatten().clamp_min(1e-5))).clamp(-15.,30.)
                    return model.decode(eq.reshape_as(z),c,s)
                _,de=timed_call(rx,DEVICE)
            else: _,de=timed_call(lambda:model.decode(received,c,15.),DEVICE)
            values.append(sh+en+de)
        table[str(c)]={'mean_ms':trimmed_mean(values),'std_ms':float(np.std(values)),
                       'p95_ms':float(np.quantile(values,.95)),'samples':len(values)}
    return table

def panel_indices(ds,batch,seed):
    g=np.random.default_rng(seed)
    # Sampling may reuse calibration images across independent channel draws; no test images are used.
    return g.choice(len(ds),batch,replace=len(ds)<batch).tolist()

@torch.inference_mode()
def collect_panels(models,classifier,ds,cfg,profiles,panels,name,cs=None):
    cs=list(cfg.controller_cs if cs is None else cs)
    folder=Path(cfg.root)/'calibration'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.pt')
    spec=dict(name=name,panels=panels,cs=cs,snrs=list(cfg.calibration_snrs),batch=cfg.controller_batch,
              models={k:model_digest(v) for k,v in models.items()},dataset_length=len(ds),profile=profiles,seed=cfg.seed)
    records=[]; completed=set()
    if checkpoint_exists(path):
        ck=safe_load(path); assert ck['spec']==spec,'Calibration inputs changed; choose a new project.'
        records=ck['records']; completed={tuple(r['key']) for r in records}
    for channel in CHANNELS:
        model=models[channel]
        for snr in cfg.calibration_snrs:
            for panel in range(panels):
                seed=cfg.seed+100000*(name!='fit')+10000*CHANNELS.index(channel)+int(snr*100)+panel
                ids=panel_indices(ds,cfg.controller_batch,seed)
                x,y=next(iter(loader(Subset(ds,ids),cfg,batch=len(ids)))); x=x.to(DEVICE); y=y.to(DEVICE)
                q=model.features(x,snr); desc=CalibratedContext.descriptor(q).tolist()
                for c in cs:
                    key=(channel,float(snr),panel,int(c))
                    if key in completed: continue
                    value,noise=measured_qos(model,classifier,x,y,c,snr,channel,profiles[channel],seed,q)
                    records.append(dict(key=list(key),channel=channel,snr=float(snr),panel=panel,c=int(c),
                        desc=desc,y=value.tolist(),noise=noise.tolist()))
                atomic_save(dict(records=records,spec=spec),path)
                print(name,channel,'SNR',snr,'panel',panel+1,'/',panels,'records',len(records),flush=True)
    flat=[{**{k:r[k] for k in ('channel','snr','panel','c')},'psnr':r['y'][0],
        'accuracy':r['y'][1],'delay_ms':r['y'][2]} for r in records]
    pd.DataFrame(flat).to_csv(folder/(name+'.csv'),index=False)
    return records

def predictive_noise(mu,reference_noise,batch):
    out=np.tile(np.asarray(reference_noise),(len(mu),1))
    acc=mu[:,1].clip(.01,.99)
    out[:,1]=np.maximum(out[:,1],acc*(1-acc)/batch)
    return out

def prepare_calibrated_bayes(fit,cal,qos_records,cfg,profiles):
    frozen_path=Path(cfg.root)/'calibration'/'frozen_bayes.pt'
    signature=dict(version=cfg.implementation_version,records=hashlib.sha256(json.dumps(
        [fit,cal,qos_records],sort_keys=True).encode()).hexdigest(),pc=cfg.gp_pc,steps=cfg.gp_steps,
        beta_min=cfg.beta_min,known_channel=cfg.known_channel_context,batch=cfg.controller_batch,
        rounds=cfg.controller_rounds,qos_mode=cfg.qos_mode,
        manual=[cfg.psnr_th,cfg.accuracy_th,cfg.delay_th])
    if checkpoint_exists(frozen_path):
        ck=safe_load(frozen_path)
        assert ck['signature']==signature,'Bayesian/QoS settings changed: use a new PROJECT_NAME.'
        print('Loaded frozen GP prior and thresholds:',frozen_path)
        cfg.control_budget_ms=ck['diagnostics']['profiled_control_budget_ms']
        return (MeasuredGP.from_state(ck['gp']),CalibratedContext.from_state(ck['mapper']),
            ck['beta'].numpy(),ck['qos'].numpy(),ck['reference_noise'].numpy(),ck['diagnostics'])
    mapper=CalibratedContext().fit(fit,cfg.gp_pc,cfg.known_channel_context)
    X=mapper.transform(fit); Y=np.array([r['y'] for r in fit]); noise=np.array([r['noise'] for r in fit])
    gp=MeasuredGP(X,Y,noise).fit(cfg.gp_steps)
    m,v=gp.predict(mapper.transform(cal)); cy=np.array([r['y'] for r in cal])
    extra_noise=gp.log_nugget.exp().detach().numpy()*gp.ys.numpy()**2
    cv=np.array([r['noise'] for r in cal])+extra_noise
    # Separate holdout calibration; future batch noise is included rather than confused with latent uncertainty.
    scores=np.abs(cy-m)/np.sqrt(v+cv)
    beta=np.maximum(cfg.beta_min,np.quantile(scores,.975,axis=0,method='higher'))
    reference_noise=np.quantile(np.array([r['noise'] for r in cal]),.75,axis=0)+extra_noise
    # Profile a full-length online history on a copy; these timing probes are not GP training observations.
    timing_gp=MeasuredGP.from_state(gp.state())
    for i in range(cfg.controller_rounds):
        r=cal[i%len(cal)]; timing_gp.append(mapper.transform([r])[0],r['y'],r['noise'])
    gp_times=[]
    tq=mapper.transform(qos_records[:min(8,len(qos_records))])
    for _ in range(3):
        timing_gp.cache=None; begin=time.perf_counter(); timing_gp.predict(tq)
        gp_times.append((time.perf_counter()-begin)*1000.)
    control_budget_ms=float(max(gp_times)*1.5+1.)
    cfg.control_budget_ms=control_budget_ms
    qm,qv=gp.predict(mapper.transform(qos_records))
    qy=np.array([r['y'] for r in qos_records]); qnoise=predictive_noise(qm,reference_noise,cfg.controller_batch)
    lower=qm-beta*np.sqrt(qv+qnoise)
    # Thresholds freeze BEFORE test. Use the worst group (channel/SNR) lower quantile, never a test quantile.
    group_bounds=[]
    for ch in CHANNELS:
        for snr in cfg.calibration_snrs:
            ids=[i for i,r in enumerate(qos_records) if r['channel']==ch and r['snr']==snr]
            p=min(np.quantile(qy[ids,0],.1),np.quantile(lower[ids,0],.1))-.5
            a=min(np.quantile(qy[ids,1],.1),np.quantile(lower[ids,1],.1))-.02
            group_bounds.append((float(p),float(a)))
    if cfg.qos_mode=='calibrated':
        psnr=max(20.,min(31.,min(x[0] for x in group_bounds)))
        accuracy=max(.30,min(.79,min(x[1] for x in group_bounds)))
        delay=max(p['p95_ms'] for rates in profiles.values() for p in rates.values())*1.5+1.+control_budget_ms/cfg.controller_batch
    else: psnr=cfg.psnr_th; accuracy=cfg.accuracy_th; delay=cfg.delay_th
    qos=np.array([psnr,accuracy,delay],dtype=np.float64)
    seed_bound_fraction=float(np.mean((lower[:,0]>=psnr)&(lower[:,1]>=accuracy)&
        ((qm[:,2]+beta[2]*np.sqrt(qv[:,2]+qnoise[:,2]))<=delay)))
    diagnostics=dict(beta=beta.tolist(),reference_noise=reference_noise.tolist(),thresholds=dict(psnr_db=psnr,accuracy=accuracy,delay_ms=delay),
        threshold_source=cfg.qos_mode,seed_calibration_bound_feasible_fraction=seed_bound_fraction,
        calibration_records=len(cal),qos_selection_records=len(qos_records),offline_gp_records=len(fit),
        profiled_control_budget_ms=control_budget_ms,
        learned_extra_noise_variance=extra_noise.tolist(),
        pca_components=cfg.gp_pc,pca_explained=mapper.explained,known_channel_context=cfg.known_channel_context,
        independent_batch_safety_guaranteed=False,scope=cfg.scope,
        minimum_quality_floor_met=bool(min(x[0] for x in group_bounds)>=20. and min(x[1] for x in group_bounds)>=.30))
    coverage=np.mean(np.abs(cy-m)<=beta*np.sqrt(v+cv),axis=0)
    diagnostics['holdout_interval_coverage']=coverage.tolist()
    write_json(diagnostics,Path(cfg.root)/'calibration'/'bayes_diagnostics.json')
    atomic_save(dict(gp=gp.state(),mapper=mapper.state(),beta=torch.tensor(beta),qos=torch.tensor(qos),
        reference_noise=torch.tensor(reference_noise),diagnostics=diagnostics,signature=signature),frozen_path)
    print(json.dumps(diagnostics,indent=2,ensure_ascii=False))
    pred=pd.DataFrame({f'{metric}_{suffix}':arr[:,j] for j,metric in enumerate(['psnr','accuracy','delay'])
        for suffix,arr in [('observed',cy),('predicted',m),('std',np.sqrt(v+cv))]})
    pred.to_csv(Path(cfg.root)/'calibration'/'heldout_predictions.csv',index=False)
    return gp,mapper,beta,qos,reference_noise,diagnostics

class BoundController:
    def __init__(self,gp,mapper,beta,qos,reference_noise,cfg,profiles):
        self.gp=MeasuredGP.from_state(gp.state()); self.mapper=mapper; self.beta=beta; self.qos=qos
        self.noise=reference_noise; self.cfg=cfg; self.profiles=profiles
    def decide(self,desc,snr,channel,t,force_c=None):
        cs=self.cfg.controller_cs; X=self.mapper.queries(desc,snr,channel,cs)
        mu,var=self.gp.predict(X); obs_noise=predictive_noise(mu,self.noise,self.cfg.controller_batch)
        radius=self.beta*np.sqrt(var+obs_noise); lo=mu-radius; hi=mu+radius
        # The latency table is a measured physical reference. A GP cannot certify a faster device by extrapolation.
        hi[:,2]=np.maximum(hi[:,2],[self.profiles[channel][str(c)]['p95_ms'] for c in cs])
        hi[:,2]+=self.cfg.control_budget_ms/self.cfg.controller_batch
        safe=(lo[:,0]>=self.qos[0])&(lo[:,1]>=self.qos[1])&(hi[:,2]<=self.qos[2])
        ids=np.flatnonzero(safe); reason='lowest_empirical_safe_rate'
        if len(ids):
            chosen=int(ids[0])
            # Information gathering stays inside the empirical safe set and close to its cheapest action.
            near=ids[np.asarray(cs)[ids]<=cs[chosen]+8]
            if t%5==4 and len(near)>1:
                chosen=int(near[np.argmax((var[near,:2]/np.array([1.,.01])).sum(1))]); reason='safe_information_probe'
        else:
            chosen=len(cs)-1; reason='outage_uncertified_max_rate'
        if force_c is not None: chosen=list(cs).index(force_c); reason='first_shift_previous_action'
        margin=np.minimum((lo[:,0]-self.qos[0])/.5,(lo[:,1]-self.qos[1])/.02)
        margin=np.minimum(margin,(self.qos[2]-hi[:,2])/.3)
        return dict(c=cs[chosen],index=chosen,X=X,mu=mu,var=var,obs_noise=obs_noise,
                    lower=lo,upper=hi,safe=safe,reason=reason,outage=not bool(len(ids)),margin=margin)
    def update(self,decision,value,noise):
        self.gp.append(decision['X'][decision['index']],value,noise)
    def reset(self): self.gp.reset()  # retains frozen offline prior, clears online observations only

def stream_condition(t,rounds):
    phase=min(3,int(t*4/max(rounds,1)))
    return [('awgn',20.),('rayleigh',15.),('rayleigh',10.),('awgn',15.)][phase]

def episode_spec(models,cfg,gp,beta,qos,run,reset,profiles):
    return dict(version=cfg.implementation_version,models={k:model_digest(v) for k,v in models.items()},
        cs=list(cfg.controller_cs),rounds=cfg.controller_rounds,batch=cfg.controller_batch,
        known_channel=cfg.known_channel_context,seed=cfg.seed,run=run,reset=reset,
        beta=np.asarray(beta).tolist(),qos=np.asarray(qos).tolist(),profiles=profiles,
        prior_digest=hashlib.sha256(gp.X0.numpy().tobytes()+gp.Y0.numpy().tobytes()+
            b''.join(v.numpy().tobytes() for v in gp.state_dict().values())).hexdigest())

@torch.inference_mode()
def run_episode(models,classifier,ds,cfg,profiles,gp,mapper,beta,qos,reference_noise,run,reset):
    controller=BoundController(gp,mapper,beta,qos,reference_noise,cfg,profiles)
    folder=Path(cfg.root)/'controller'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'run_{run:03d}_reset_{int(reset)}.pt'
    rows=[]; snapshots=[]; pending_reset=False; previous_c=48
    spec=episode_spec(models,cfg,gp,beta,qos,run,reset,profiles)
    if checkpoint_exists(path):
        ck=safe_load(path); assert ck['spec']==spec,'Controller settings changed: use a different project.'
        rows=ck['rows']; snapshots=ck['snapshots']; pending_reset=ck['pending_reset']; previous_c=ck['previous_c']
        controller.gp.X=ck['X']; controller.gp.Y=ck['Y']; controller.gp.V=ck['V']; controller.gp.cache=None
    for t in range(len(rows),cfg.controller_rounds):
        if pending_reset: controller.reset(); pending_reset=False
        channel,snr=stream_condition(t,cfg.controller_rounds); model=models[channel]
        changed=t>0 and (channel,snr)!=stream_condition(t-1,cfg.controller_rounds)
        draw_seed=cfg.seed+run*100000+t*71
        ids=panel_indices(ds,cfg.controller_batch,draw_seed)
        x,y=next(iter(loader(Subset(ds,ids),cfg,batch=len(ids)))); x=x.to(DEVICE); y=y.to(DEVICE)
        q=model.features(x,snr)
        tick=time.perf_counter()
        desc=mapper.descriptor(q)
        decision=controller.decide(desc,snr,channel,t,force_c=previous_c if changed else None)
        control_ms=(time.perf_counter()-tick)*1000.
        value,noise=measured_qos(model,classifier,x,y,decision['c'],snr,channel,profiles[channel],draw_seed,q)
        # Data delay is the independently measured FP32 profile for this ratio; control overhead is measured each round.
        # It is a profile-based latency estimate, not the paper's 64-image contemporaneous latency observation.
        total_delay=float(value[2]+control_ms/len(x))
        controller.update(decision,value,noise)
        pending_reset=bool(reset and changed)  # first changed exposure uses previous rate; next round clears online history
        j=decision['index']; empirical_safe=bool(decision['safe'][j])
        p_bad=bool(value[0]<qos[0]); a_bad=bool(value[1]<qos[1]); d_bad=bool(total_delay>qos[2])
        oracle_c=None; oracle_outage=None
        if cfg.oracle_every>0 and t%cfg.oracle_every==0:
            feasible=[]
            for c in cfg.controller_cs:
                val,_=measured_qos(model,classifier,x,y,c,snr,channel,profiles[channel],draw_seed,q)
                if val[0]>=qos[0] and val[1]>=qos[1] and val[2]<=qos[2]: feasible.append(c)
            oracle_c=min(feasible) if feasible else None; oracle_outage=not bool(feasible)
            # Counterfactual results are NEVER appended to the GP. They are evaluation-only diagnostics.
        row=dict(run=run,reset=reset,round=t+1,channel=channel,snr=snr,c=decision['c'],
            payload_ratio=decision['c']/96.,transmitted_ratio=transmitted_ratio(model,decision['c']),
            psnr=float(value[0]),accuracy=float(value[1]),profile_data_ms=float(value[2]),
            control_ms=control_ms,total_delay_estimate_ms=total_delay,
            predicted_psnr=float(decision['mu'][j,0]),predicted_accuracy=float(decision['mu'][j,1]),
            psnr_lower=float(decision['lower'][j,0]),accuracy_lower=float(decision['lower'][j,1]),
            safe_count=int(decision['safe'].sum()),selected_empirical_safe=empirical_safe,
            outage=bool(decision['outage']),reason=decision['reason'],
            psnr_violation=p_bad,accuracy_violation=a_bad,delay_violation=d_bad,
            any_qos_violation=bool(p_bad or a_bad or d_bad),uncertified_transmission=not empirical_safe,
            paper_psnr_violation=bool(value[0]<31.),paper_accuracy_violation=bool(value[1]<.79),
            paper_delay_violation_on_this_hardware=bool(total_delay>5.4),
            declared_change=changed,reset_after_this_round=pending_reset,oracle_c=oracle_c,oracle_outage=oracle_outage,
            gp_online_observations=len(controller.gp.X)-len(controller.gp.X0))
        rows.append(row); previous_c=decision['c']
        if run==0 and t in sorted(set([0,cfg.controller_rounds//4,cfg.controller_rounds//2,cfg.controller_rounds-1])):
            snapshots.append(dict(round=t+1,cs=list(cfg.controller_cs),margin=decision['margin'].tolist(),
                safe=decision['safe'].tolist(),psnr_lower=decision['lower'][:,0].tolist(),
                accuracy_lower=decision['lower'][:,1].tolist()))
        atomic_save(dict(spec=spec,rows=rows,snapshots=snapshots,pending_reset=pending_reset,previous_c=previous_c,
            X=controller.gp.X,Y=controller.gp.Y,V=controller.gp.V),path)
        if (t+1)%10==0 or t==0:
            print('controller',run,'reset',reset,'round',t+1,'c',row['c'],'safe',row['safe_count'],
                'PSNR',round(row['psnr'],2),'accuracy',round(row['accuracy'],3),'outage',row['outage'],flush=True)
    return rows,snapshots

@torch.inference_mode()
def frozen_awgn_stress(model,classifier,ds,cfg,profile,qos):
    # Reproduces the important physical stress separately. No receiver/model switching is hidden here.
    rows=[]
    for channel in CHANNELS:
        for k in range(2 if cfg.profile=='debug' else 8):
            ids=panel_indices(ds,cfg.controller_batch,cfg.seed+811+k)
            x,y=next(iter(loader(Subset(ds,ids),cfg,batch=len(ids)))); x=x.to(DEVICE); y=y.to(DEVICE)
            value,_=measured_qos(model,classifier,x,y,48,15.,channel,profile,cfg.seed+811+k)
            rows.append(dict(channel=channel,psnr=value[0],accuracy=value[1],
                psnr_violation=bool(value[0]<qos[0]),accuracy_violation=bool(value[1]<qos[1])))
    frame=pd.DataFrame(rows); frame.to_csv(Path(cfg.root)/'frozen_transceiver_stress.csv',index=False)
    print('Frozen transceiver stress at c=48, SNR=15:\n',frame.groupby('channel')[['psnr','accuracy']].mean())
    return frame

def show_v3(frame,snapshots,grid,qos,cfg):
    folder=Path(cfg.root)/'figures'; folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
    for reset,group in frame.groupby('reset'):
        a=group.groupby('round').mean(numeric_only=True)
        for ax,col in zip(axes,['transmitted_ratio','psnr','accuracy','total_delay_estimate_ms']):
            ax.plot(a.index,a[col],label=f'reset={reset}')
    for ax,threshold in zip(axes[1:],qos): ax.axhline(threshold,color='red',ls='--')
    for ax,label in zip(axes,['Transmitted complex symbols / 3072','PSNR (dB)','Accuracy','Profile data + control/B (ms)']):
        ax.set_ylabel(label); ax.grid(alpha=.25); ax.legend()
    axes[-1].set_xlabel('Controller round'); fig.tight_layout(); fig.savefig(folder/'controller.png',dpi=140); render_plot()
    if snapshots:
        fig,axes=plt.subplots(len(snapshots),1,figsize=(10,2.4*len(snapshots)),squeeze=False)
        for ax,s in zip(axes[:,0],snapshots):
            ratios=np.array(s['cs'])/96.; margin=np.array(s['margin']); mask=np.array(s['safe'])
            ax.plot(ratios,margin,'o-'); ax.scatter(ratios[mask],margin[mask],c='green',label='empirical safe candidates')
            ax.axhline(0,color='black',ls='--'); ax.set_title(f"round {s['round']}"); ax.set_ylabel('scaled safety margin'); ax.legend()
        axes[-1,0].set_xlabel('Payload ratio'); fig.tight_layout(); fig.savefig(folder/'safe_sets.png',dpi=140); render_plot()
    if len(grid):
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for j,ch in enumerate(CHANNELS):
            for c,g in grid[grid.channel==ch].groupby('c'):
                axes[0,j].plot(g.snr_db,g.mean_image_psnr_db,'o-',label=f'c={c}')
                axes[1,j].plot(g.snr_db,g.accuracy*100,'o-',label=f'c={c}')
                if cfg.full_table_ii and c in BENCH_CS:
                    i=BENCH_CS.index(c); axes[0,j].plot(SNRS,PAPER_PSNR[ch][i],'--',alpha=.45)
                    axes[1,j].plot(SNRS,np.array(PAPER_ACC[ch][i])*100,'--',alpha=.45)
            axes[0,j].set_title(ch+' | '+('paper reference dashed' if cfg.full_table_ii else 'measured preview'))
        for ax in axes.flat: ax.grid(alpha=.2); ax.legend()
        axes[0,0].set_ylabel('PSNR (dB)'); axes[1,0].set_ylabel('Accuracy (%)')
        fig.tight_layout(); fig.savefig(folder/'transceiver.png',dpi=140); render_plot()
    plt.close('all')

def summarize_controller(frame,cfg):
    rows=[]
    for reset,g in frame.groupby('reset'):
        oracle=g[g.oracle_outage.notna()]
        unique=int(g.c.nunique()); outages=float(g.outage.mean())
        rows.append(dict(reset=bool(reset),rounds=len(g),mean_payload_ratio=float(g.payload_ratio.mean()),
            mean_transmitted_ratio=float(g.transmitted_ratio.mean()),distinct_rates=unique,
            empty_safe_set_pct=100*outages,uncertified_transmission_pct=100*float(g.uncertified_transmission.mean()),
            observed_qos_violation_pct=100*float(g.any_qos_violation.mean()),
            psnr_prediction_rmse_db=float(np.sqrt(np.mean((g.predicted_psnr-g.psnr)**2))),
            accuracy_prediction_rmse_pp=100*float(np.sqrt(np.mean((g.predicted_accuracy-g.accuracy)**2))),
            selected_psnr_lower_bound_miss_pct=100*float(np.mean(g.psnr<g.psnr_lower)),
            selected_accuracy_lower_bound_miss_pct=100*float(np.mean(g.accuracy<g.accuracy_lower)),
            psnr_violation_pct=100*float(g.psnr_violation.mean()),accuracy_violation_pct=100*float(g.accuracy_violation.mean()),
            delay_violation_pct=100*float(g.delay_violation.mean()),
            paper_psnr_violation_pct=100*float(g.paper_psnr_violation.mean()),
            paper_accuracy_violation_pct=100*float(g.paper_accuracy_violation.mean()),
            oracle_probe_outage_pct=100*float(oracle.oracle_outage.astype(float).mean()) if len(oracle) else None,
            calibrated_functional_demo_pass=bool(cfg.profile!='debug' and unique>1 and outages<.10 and g.any_qos_violation.mean()<.20)))
    summary=pd.DataFrame(rows); summary.to_csv(Path(cfg.root)/'controller_summary.csv',index=False)
    print(summary.to_string(index=False)); return summary

def stable_profiles(models,data,cfg):
    folder=Path(cfg.root)/'calibration'; folder.mkdir(exist_ok=True)
    path=folder/'latency_profiles.pt'
    hardware=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else platform.processor()+' CPU'
    spec=dict(hardware=hardware,models={k:model_digest(v) for k,v in models.items()},cs=list(cfg.controller_cs),
              torch=str(torch.__version__),rounds=cfg.timing_rounds,repeats=cfg.timing_repeats)
    if checkpoint_exists(path):
        ck=safe_load(path)
        if ck['spec']!=spec: raise RuntimeError('GPU/latency configuration changed: use a new PROJECT_NAME for control measurements. Training checkpoints remain reusable.')
        return ck['profiles']
    profiles={}
    for ch,model in models.items():
        # A single robust transceiver needs one hardware profile, independent of simulated channel label.
        if ch=='rayleigh' and models['awgn'] is model: profiles[ch]=profiles['awgn']
        else: profiles[ch]=profile_v3(model,data,cfg)
    atomic_save(dict(spec=spec,profiles=profiles),path); return profiles

def run_v3(cfg):
    root=Path(cfg.root); root.mkdir(parents=True,exist_ok=True); seed_all(cfg.seed)
    spec_path=root/'training_settings.json'; spec=v3_spec(cfg)
    if spec_path.exists() and json.loads(spec_path.read_text(encoding='utf-8'))!=spec:
        raise RuntimeError('Training settings differ from this project: change PROJECT_NAME. Existing files are preserved.')
    write_json(spec,spec_path); write_json(asdict(cfg),root/'config.json')
    write_json(dict(python=sys.version,torch=str(torch.__version__),torchvision=str(torchvision.__version__),
        gpu=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else None,profile=cfg.profile),root/'environment.json')
    data=get_data(cfg); classifier=import_classifier(data,cfg)
    clean=classifier_accuracy(classifier,data['val'],cfg)
    print('Frozen classifier clean validation accuracy:',clean)
    if cfg.profile=='research' and clean<.65:
        raise RuntimeError('Clean classifier accuracy <65%. Fix/reuse the classifier before semantic training or QoS calibration.')
    if cfg.mode=='repair_v2' and cfg.profile=='research':
        models={ch:import_legacy(cfg,ch)[0] for ch in CHANNELS}
        print('repair_v2: each declared channel uses its matched v2 model. This includes an explicit model switch.')
    else:
        model=train_robust(data,classifier,cfg); models={ch:model for ch in CHANNELS}
    profiles=stable_profiles(models,data,cfg)
    # Disjoint calibration roles: fit=old gp_fit; interval cal=first half gp_cal; QoS selection=second half.
    n=len(data['gp_cal']); half=max(1,n//2)
    cal_ds=Subset(data['gp_cal'],range(half)); qos_ds=Subset(data['gp_cal'],range(half,n))
    if not len(qos_ds): raise ValueError('Need at least two calibration images.')
    fit=collect_panels(models,classifier,data['gp_fit'],cfg,profiles,cfg.fit_panels,'fit')
    cal=collect_panels(models,classifier,cal_ds,cfg,profiles,cfg.cal_panels,'interval')
    qrecords=collect_panels(models,classifier,qos_ds,cfg,profiles,max(4,cfg.cal_panels*2) if cfg.profile=='research' else 1,'qos',cs=[48])
    # Small exact GPs are often slower with dozens of CPU threads. Networks remain on GPU.
    torch.set_num_threads(min(torch.get_num_threads(),4))
    gp,mapper,beta,qos,noise,diagnostics=prepare_calibrated_bayes(fit,cal,qrecords,cfg,profiles)
    stress=frozen_awgn_stress(models['awgn'],classifier,data['test'],cfg,profiles['awgn'],qos)
    rows=[]; snaps=[]
    for run in range(cfg.controller_runs):
        for reset in (True,False):
            r,s=run_episode(models,classifier,data['test'],cfg,profiles,gp,mapper,beta,qos,noise,run,reset)
            rows.extend(r)
            if run==0 and reset: snaps=s
    frame=pd.DataFrame(rows); frame.to_csv(root/'controller.csv',index=False); summary=summarize_controller(frame,cfg)
    grids=[]
    for ch,model in models.items():
        cs=BENCH_CS if cfg.full_table_ii else ([12,24,48] if cfg.profile!='debug' else [12,48])
        snrs=SNRS if cfg.full_table_ii else [10.,15.,20.]
        grid=evaluate_grid(model,classifier,data['test'],cfg,ch,cfg.test_repeats,cfg.final_test_images,cs,snrs)
        grid['transmitted_ratio']=[transmitted_ratio(model,int(c)) for c in grid.c]
        grids.append(grid)
    grid=pd.concat(grids,ignore_index=True); grid.to_csv(root/'transceiver_test.csv',index=False)
    paper_audit=dict(uses_full_table_ii_grid=cfg.full_table_ii,exact_paper_reproduction=False,
        pilot_receiver=cfg.receiver if cfg.mode=='robust_train' else 'legacy paper_blind',
        learned_controller_uses_offline_observations=True,declared_channel_in_context=cfg.known_channel_context,
        threshold_source=cfg.qos_mode,clean_validation_accuracy=clean,test_images=cfg.final_test_images,
        channel_repeats=cfg.test_repeats,latency_source='independent FP32 data-path profile + measured per-round GP control/B',
        calibrated_demo_is_paper_reproduction=False,synthetic_debug=cfg.profile=='debug',
        scope=cfg.scope)
    if cfg.full_table_ii:
        paper_audit.update(mean_psnr_gap_db=float(grid.psnr_gap_db.mean()),worst_psnr_gap_db=float(grid.psnr_gap_db.min()),
            mean_accuracy_gap_pp=float(100*grid.accuracy_gap.mean()),
            table_ii_numerical_targets_met=bool(cfg.profile=='research' and (grid.psnr_gap_db>=-.3).all() and (grid.accuracy_gap>=-.01).all()))
    write_json(paper_audit,root/'experiment_audit.json')
    show_v3(frame,snaps,grid,qos,cfg)
    print('Saved results and checkpoints:',root)
    return dict(cfg=cfg,summary=summary,controller=frame,grid=grid,diagnostics=diagnostics,audit=paper_audit)

@dataclass
class V4Config(V3Config):
    implementation_version: str = '4.0-performance-validation'
    shared_channels: int = 32
    max_width: int = 384
    minimum_width_fraction: float = .5
    warmup_epochs: int = 30
    pilot_epochs: int = 12
    joint_epochs: int = 600
    tune_epochs: int = 60
    val_images: int = 640
    controller_batch: int = 256
    fit_panels: int = 6
    cal_panels: int = 4
    calibration_snrs: tuple = (10.,15.,20.)
    controller_cs: tuple = (6,8,12,16,20,24,32,40,48)
    known_channel_context: bool = False
    link_context: bool = True
    tta_search: bool = True
    full_table_ii: bool = True
    final_test_images: int = 10000
    test_repeats: int = 3
    primary_accuracy: float = .79
    primary_psnr: float = 31.
    scenarios: tuple = ('paper_shift','snr_sweep')
    scope: str = 'performance extension; validation-selected model; original numerical targets audited separately'

def configure_v4(cfg,budget='full'):
    auto=cfg.batch==0; cfg.mode='robust_train'; cfg.qos_mode='calibrated'
    cfg=configure_v3(cfg)
    if cfg.profile=='debug':
        cfg.shared_channels=8; cfg.minimum_width_fraction=.25
        cfg.pilot_epochs=cfg.joint_epochs=cfg.tune_epochs=cfg.warmup_epochs=1
        cfg.tta_search=False; cfg.scenarios=('paper_shift',)
    elif budget=='quick':
        cfg.warmup_epochs=5; cfg.pilot_epochs=3; cfg.joint_epochs=100; cfg.tune_epochs=15
    elif budget!='full': raise ValueError('budget must be full or quick')
    if cfg.profile=='research' and auto:
        gb=torch.cuda.get_device_properties(0).total_memory/2**30
        cfg.batch=16 if gb<20 else (32 if gb<40 else 64)
    assert 0<cfg.minimum_width_fraction<=1 and cfg.shared_channels>=1
    assert cfg.pilot_epochs>0 and cfg.tune_epochs>0
    return cfg

class RateFiLM(nn.Module):
    # Identity initialization, channel-prefix affine conditioning on nominal/estimated SNR and payload rate.
    def __init__(self,channels):
        super().__init__(); self.fc1=nn.Linear(2,32); self.fc2=nn.Linear(32,2*channels); self.channels=channels
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)
    def forward(self,x,snr,c):
        s=snr_vector(snr,len(x),x.device)
        inp=torch.stack([s/20.,torch.full_like(s,float(c)/48.)],1)
        affine=self.fc2(F.silu(self.fc1(inp)))
        gain,bias=affine[:,:self.channels],affine[:,self.channels:]
        width=x.shape[1]
        return x*(1.+.2*torch.tanh(gain[:,:width]))[:,:,None,None]+.1*torch.tanh(bias[:,:width])[:,:,None,None]

class PerformanceJSCC(RobustSlimmableJSCC):
    def __init__(self,cfg):
        super().__init__(cfg); w=cfg.max_width
        self.minimum_width_fraction=cfg.minimum_width_fraction; self.inference_micro=cfg.batch
        self.shared=SlimBlock(3,cfg.shared_channels,stride=2,residual=False)
        self.enc[0]=RefinedSlimBlock(cfg.shared_channels,w,stride=2,residual=True)
        self.encoder_film=nn.ModuleList([RateFiLM(w) for _ in range(3)])
        self.decoder_film=nn.ModuleList([RateFiLM(w) for _ in range(4)])
    def width(self,c):
        assert int(c)==c and c in CS
        return math.ceil(self.width_max*(self.minimum_width_fraction+(1-self.minimum_width_fraction)*c/48.))
    def features(self,x,snr):
        return self.shared(x,len(self.shared.alpha),snr_vector(snr,len(x),x.device))
    def encode(self,q,c,snr):
        s=snr_vector(snr,len(q),q.device); z=q; width=self.width(c)
        for i,block in enumerate(self.enc):
            z=block(z,int(c) if i==3 else width,s)
            if i<3:z=self.encoder_film[i](z,s,c)
        return power_normalize(z)
    def decode(self,z,c,snr):
        s=snr_vector(snr,len(z),z.device); y=z; width=self.width(c)
        for block,film in zip(self.dec,self.decoder_film): y=film(block(y,width,s),s,c)
        return torch.sigmoid(self.out(y,3))
    def from_features(self,q,c,snr,channel,noise=None,h=None,pilot_noise=None):
        # Keep controller B=256 independent of GPU micro batch. Draw the whole channel once, then slice.
        if self.training or len(q)<=self.inference_micro:
            return super().from_features(q,c,snr,channel,noise,h,pilot_noise)
        s=snr_vector(snr,len(q),q.device)
        if noise is None: noise=torch.randn(len(q),32*int(c),2,device=q.device)
        if h is None: h=torch.randn(len(q),1,2,device=q.device)/math.sqrt(2.)
        if pilot_noise is None: pilot_noise=torch.randn(len(q),self.pilot_symbols,2,device=q.device)
        result=[]
        for start in range(0,len(q),self.inference_micro):
            end=start+self.inference_micro
            result.append(super().from_features(q[start:end],c,s[start:end],channel,
                noise[start:end],h[start:end],pilot_noise[start:end]))
        return torch.cat(result)

class EvaluationClassifier(nn.Module):
    def __init__(self,base,policy='identity',micro=32):
        super().__init__(); self.base=base; self.policy=policy; self.micro=micro
    def forward(self,x):
        outputs=[]
        for start in range(0,len(x),self.micro):
            z=x[start:start+self.micro]; views=[z]
            if self.policy in ('flip','shift_flip'):views.append(z.flip(-1))
            if self.policy=='shift_flip':
                padded=F.pad(z,(2,2,2,2),mode='reflect')
                for top,left in ((0,2),(4,2)):
                    view=padded[:,:,top:top+32,left:left+32]; views.extend([view,view.flip(-1)])
            outputs.append(torch.stack([self.base(v).float() for v in views]).mean(0))
        return torch.cat(outputs)

def select_evaluator(data,cfg):
    base=import_classifier(data,cfg); folder=Path(cfg.root)/'classifier';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'evaluation_policy.pt'; digest=model_digest(base)
    policies=['identity','flip','shift_flip'] if cfg.tta_search else ['identity']
    spec=dict(base_digest=digest,policies=policies,validation_images=len(data['val']))
    if checkpoint_exists(path):
        ck=safe_load(path);assert ck['spec']==spec,'Classifier evaluation policy changed: use a new project.'
        chosen=ck['chosen'];clean=ck['accuracy']
    else:
        rows=[]
        for policy in policies:
            accuracy=classifier_accuracy(EvaluationClassifier(base,policy,cfg.batch).to(DEVICE),data['val'],cfg)
            rows.append(dict(policy=policy,accuracy=accuracy))
        # Strict improvement only; ties retain the cheaper policy. No test images select TTA.
        winner=max(rows,key=lambda r:r['accuracy']);chosen=winner['policy'];clean=winner['accuracy']
        pd.DataFrame(rows).to_csv(folder/'tta_validation.csv',index=False)
        atomic_save(dict(spec=spec,chosen=chosen,accuracy=clean),path)
    evaluator=EvaluationClassifier(base,chosen,cfg.batch).to(DEVICE).eval()
    for p in evaluator.parameters():p.requires_grad_(False)
    print('Frozen evaluator:',chosen,'clean validation:',clean)
    return evaluator,float(clean)

def evaluator_signature(classifier):
    return dict(weights=model_digest(classifier),policy=getattr(classifier,'policy','identity'))

def classifier_semantics(evaluator,x):
    base=evaluator.base if isinstance(evaluator,EvaluationClassifier) else evaluator
    net=base.net
    if not hasattr(net,'layer3'): return base(x),F.adaptive_avg_pool2d(x,4)
    z=(x-base.mean)/base.std
    z=net.maxpool(net.relu(net.bn1(net.conv1(z))));z=net.layer1(z);z=net.layer2(z);features=net.layer3(z)
    z=net.layer4(features); logits=net.fc(net.avgpool(z).flatten(1))
    return logits,F.normalize(F.adaptive_avg_pool2d(features,4),dim=1,eps=1e-6)

def performance_spec(cfg):
    keys=['implementation_version','profile','seed','max_width','shared_channels','minimum_width_fraction','receiver',
          'pilot_symbols','warmup_epochs','pilot_epochs','joint_epochs','tune_epochs','effective_batch','val_images',
          'eval_every','tta_search','legacy_root']
    return {k:getattr(cfg,k) for k in keys}

def warm_start_performance(model,cfg):
    path=Path(cfg.legacy_root)/'awgn'/'selected_transceiver.pt'
    if not checkpoint_exists(path):return dict(source=None,exact=0,expanded=0)
    incoming=safe_load(path)['model'];current=model.state_dict();exact=expanded=0
    for key,new in current.items():
        if key not in incoming:continue
        old=incoming[key]
        if new.shape==old.shape:new.copy_(old);exact+=1
        elif len(new.shape)==len(old.shape) and all(n>=o for n,o in zip(new.shape,old.shape)):
            slices=tuple(slice(0,n) for n in old.shape)
            # AFB's SNR column is the LAST column, so it cannot be copied as an ordinary prefix.
            if key.endswith('.af.w1'):
                new[:old.shape[0],:old.shape[1]-1].copy_(old[:,:-1])
                new[:old.shape[0],old.shape[1]-1:-1].zero_();new[:old.shape[0],-1].copy_(old[:,-1])
            else:
                new[slices].copy_(old)
                if (key.endswith('.weight') or key.endswith('.af.w2')) and new.ndim>=2 and new.shape[1]>old.shape[1]:
                    new[:old.shape[0],old.shape[1]:].zero_()
            expanded+=1
    model.load_state_dict(current)
    result=dict(source=str(path),exact=exact,expanded=expanded,exact_resume=False)
    print('Prefix initialization from v2:',result);return result

def target_metrics(frame):
    bench=frame[frame.c.isin(BENCH_CS)]
    if len(bench)==0:
        score=float(frame.mean_image_psnr_db.mean()+5*frame.accuracy.mean())
        return dict(score=score,mean_psnr_gap=None,mean_accuracy_gap_pp=None,targets_met=False)
    p=np.maximum(-bench.psnr_gap_db.to_numpy(),0.);a=np.maximum(-bench.accuracy_gap.to_numpy(),0.)/.05
    # Only actual validation measurements enter this score. Reference numbers are comparison targets, not labels.
    cost=p.mean()+2.*a.mean()+.2*np.quantile(p,.9)+.2*np.quantile(a,.9)
    return dict(score=-float(cost),mean_psnr_gap=float(bench.psnr_gap_db.mean()),
        mean_accuracy_gap_pp=float(100*bench.accuracy_gap.mean()),
        targets_met=bool((bench.psnr_gap_db>=-.3).all() and (bench.accuracy_gap>=-.01).all()))

@torch.inference_mode()
def performance_panel(model,classifier,data,cfg,full_width=False):
    cs=[48] if full_width else BENCH_CS
    snrs=SNRS
    if cfg.profile=='debug':cs=[12,48];snrs=[10.,20.]
    frames=[evaluate_grid(model,classifier,data['val'],cfg,ch,1,cfg.val_images,cs,snrs) for ch in CHANNELS]
    frame=pd.concat(frames,ignore_index=True)
    metrics=target_metrics(frame)
    if full_width:metrics['score']=float(frame.mean_image_psnr_db.mean()+5*frame.accuracy.mean())
    return frame,metrics

def reconstruction_loss(errors,blend):
    # log1p(MSE/epsilon) approximates the per-image log-MSE objective while retaining finite gradients.
    return (1-blend)*errors.mean()+blend*.002*torch.log1p(errors/1e-5).mean()

def update_performance(model,ema,opt,scaler,x,y,cfg,classifier,stage,step,rate_weights):
    model.train();opt.zero_grad(set_to_none=True)
    if stage['kind']=='warmup':choices=[48]
    else:choices=list(dict.fromkeys([48,BENCH_CS[step%4],random.choices(BENCH_CS,rate_weights,k=1)[0],random.choice(cfg.controller_cs)]))
    x=x.to(DEVICE,non_blocking=True);y=y.to(DEVICE,non_blocking=True)
    total=torch.zeros((),device=DEVICE);n=len(x);cut=max(1,n//2)
    # Every effective batch sees both channels. Stratification covers the whole nominal SNR range.
    for channel,start,end in [('awgn',0,cut),('rayleigh',cut,n)]:
        count=end-start
        if not count:continue
        snrs=((torch.arange(count)+torch.rand(count))*20/count)[torch.randperm(count)]
        for lo in range(start,end,cfg.batch):
            hi=min(end,lo+cfg.batch);xi=x[lo:hi].to(DEVICE);yi=y[lo:hi].to(DEVICE);s=snrs[lo-start:hi-start].to(DEVICE)
            flips=torch.rand(len(xi),device=DEVICE)<.5;xi=torch.where(flips[:,None,None,None],xi.flip(-1),xi)
            amp=cfg.amp and DEVICE.type=='cuda';dtype=torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
            clean_logits=clean_features=None
            if stage['semantic']>0 or stage['feature']>0:
                with torch.no_grad():clean_logits,clean_features=classifier_semantics(classifier,xi[:8])
            for c in choices:
                with torch.autocast(device_type=DEVICE.type,dtype=dtype,enabled=amp):
                    rec=model(xi,c,s,channel);loss=reconstruction_loss(mse_each(rec,xi),stage['blend'])
                    if clean_logits is not None:
                        logits,features=classifier_semantics(classifier,rec[:8].float())
                        sem=.5*F.cross_entropy(logits,yi[:8])+.5*F.kl_div(F.log_softmax(logits/2.,1),F.softmax(clean_logits/2.,1),reduction='batchmean')*4.
                        feat=(features-clean_features).square().sum(1).mean()
                        loss=loss+stage['semantic']*sem+stage['feature']*feat
                    loss=loss*(len(xi)/n)/len(choices)
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                scaler.scale(loss).backward();total.add_(loss.detach())
    scaler.unscale_(opt);grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not scaler.is_enabled())
    if torch.isfinite(grad):scaler.step(opt);scaler.update();ema.update(model);stepped=True
    elif scaler.is_enabled():scaler.update(new_scale=max(1.,scaler.get_scale()/2));stepped=False
    else:raise FloatingPointError('Non-finite gradients')
    return total.item(),stepped

def run_performance_stage(model,classifier,data,cfg,stage,stop_after_updates=None):
    folder=Path(cfg.root)/'transceiver'/stage['name'];folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt';best=folder/'best.pt'
    spec=dict(training=performance_spec(cfg),stage=stage,classifier=evaluator_signature(classifier))
    opt=torch.optim.AdamW(model.parameters(),lr=stage['lr'],weight_decay=1e-6)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,stage['epochs'],eta_min=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg.amp and DEVICE.type=='cuda' and not torch.cuda.is_bf16_supported())
    ema=EMA(model,.995);epoch=cursor=step=0;best_score=-float('inf');total_loss=0.;weights=[1.]*4;updates=0
    if checkpoint_exists(last):
        ck=safe_load(last);assert ck['spec']==spec,'Stage settings changed: use a new project.'
        model.load_state_dict(ck['model']);ema.model.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']);restore_precision_scaler(scaler,ck['scaler'])
        epoch=ck['epoch'];cursor=ck['cursor'];step=ck['step'];total_loss=ck['total_loss'];weights=ck['weights'];best_score=ck['best_score']
        restore_rng(ck['rng']);print('Resume',stage['name'],'epoch',epoch+1,'cursor',cursor)
    def save():
        atomic_save(dict(spec=spec,model=cpu_state(model),ema=cpu_state(ema.model),optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),epoch=epoch,cursor=cursor,step=step,
            total_loss=total_loss,weights=weights,best_score=best_score,rng=rng_state()),last)
        print('Checkpoint saved:',last,'completed epochs',epoch,'cursor',cursor,flush=True)
    saved=time.monotonic();ds=training_plain_data(data)
    while epoch<stage['epochs']:
        tick=time.monotonic();progress_at=tick;progress_cursor=cursor
        for x,y in epoch_loader(ds,cfg,epoch,cursor):
            loss,stepped=update_performance(model,ema,opt,scaler,x,y,cfg,classifier,stage,step,weights)
            step+=1;updates+=1;total_loss+=loss*len(x);cursor+=len(x)
            if updates%20==0 or cursor>=len(ds):
                if DEVICE.type=='cuda':torch.cuda.synchronize()
                now=time.monotonic();peak=torch.cuda.max_memory_allocated()/2**30 if DEVICE.type=='cuda' else 0.
                print('transceiver progress',stage['name'],'epoch',epoch+1,'images',cursor,'/',len(ds),
                      'source_images/s',round((cursor-progress_cursor)/max(now-progress_at,1e-9),1),
                      'loss',round(loss,6),'peak_GiB',round(peak,2),flush=True)
                progress_at=now;progress_cursor=cursor

            if time.monotonic()-saved>=cfg.checkpoint_minutes*60:save();saved=time.monotonic()
            if STOP_REQUESTED:save();raise KeyboardInterrupt('Transceiver saved at an effective-batch boundary.')
            if stop_after_updates is not None and updates>=stop_after_updates:save();raise InterruptedError('Deliberate restart test')
        scheduler.step()
        if epoch==0 or (epoch+1)%cfg.eval_every==0 or epoch+1==stage['epochs']:
            frame,metrics=performance_panel(ema.model,classifier,data,cfg,stage['kind']=='warmup')
            frame.to_csv(folder/f'validation_{epoch+1:04d}.csv',index=False)
            for i,c in enumerate(BENCH_CS):
                f=frame[frame.c==c]
                if len(f) and 'psnr_gap_db' in f:
                    deficit=max(0.,-float(f.psnr_gap_db.mean()))+max(0.,-float(f.accuracy_gap.mean()))/.05
                    weights[i]=min(8.,1.+deficit)
            if metrics['score']>best_score:
                best_score=metrics['score'];atomic_save(dict(spec=spec,model=cpu_state(ema.model),metrics=metrics),best)
                frame.to_csv(folder/'best_validation.csv',index=False)
        row=dict(epoch=epoch+1,loss=total_loss/max(cursor,1),seconds=time.monotonic()-tick,score=best_score,lr=scheduler.get_last_lr()[0])
        with (folder/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(stage['name'],row,flush=True);epoch+=1;cursor=0;total_loss=0.;save();saved=time.monotonic()
    ck=safe_load(best);model.load_state_dict(ck['model']);model.eval()
    return ck['metrics'],pd.read_csv(folder/'best_validation.csv')

def make_stage(name,kind,epochs,lr,blend=0.,semantic=0.,feature=0.):
    return dict(name=name,kind=kind,epochs=epochs,lr=lr,blend=blend,semantic=semantic,feature=feature)

def restore_precision_scaler(scaler,state):
    # A server restart can move from BF16 hardware (disabled scaler) to FP16 hardware (enabled scaler).
    if not scaler.is_enabled():return 'disabled_on_current_device'
    if state:scaler.load_state_dict(state);return 'restored'
    print('Precision device changed: initialize a fresh FP16 scaler; keep model/optimizer/scheduler/RNG state.')
    return 'initialized_after_precision_change'

def choose_finetune(rows,frames,base_frame):
    keys=['channel','c','snr_db'];base=base_frame.set_index(keys).mean_image_psnr_db
    for row,frame in zip(rows,frames):
        delta=frame.set_index(keys).mean_image_psnr_db-base
        row['mean_psnr_change']=float(delta.mean());row['q10_psnr_change']=float(delta.quantile(.1))
        row['passes_psnr_guard']=bool(delta.mean()>=-.15 and delta.quantile(.1)>=-.4)
    allowed=[r for r in rows if r['passes_psnr_guard']]
    return max(allowed,key=lambda r:r['score']) if allowed else None

def train_performance(data,classifier,cfg):
    model=PerformanceJSCC(cfg).to(DEVICE);folder=Path(cfg.root)/'transceiver';folder.mkdir(parents=True,exist_ok=True)
    spec=dict(training=performance_spec(cfg),classifier=evaluator_signature(classifier));selected=folder/'selected.pt'
    if checkpoint_exists(selected):
        ck=safe_load(selected);assert ck['spec']==spec,'Selected model configuration changed.'
        model.load_state_dict(ck['model']);return model.eval()
    write_json(warm_start_performance(model,cfg),folder/'initialization.json')
    run_performance_stage(model,classifier,data,cfg,make_stage('warmup','warmup',cfg.warmup_epochs,2e-4))
    initial=cpu_state(model);pilots=[]
    candidates=[(1e-4,.2),(2e-4,.2),(3e-4,.2),(2e-4,0.)]
    if cfg.profile=='debug':candidates=[(2e-4,.2),(2e-4,0.)]
    for i,(lr,blend) in enumerate(candidates):
        model.load_state_dict(initial);seed_all(cfg.seed+100)
        metrics,_=run_performance_stage(model,classifier,data,cfg,make_stage(f'pilot_{i}','joint',cfg.pilot_epochs,lr,blend))
        pilots.append(dict(index=i,lr=lr,blend=blend,**metrics))
    winner=max(pilots,key=lambda p:p['score']);write_json(pilots,folder/'pilot_selection.json')
    model.load_state_dict(safe_load(folder/f"pilot_{winner['index']}"/'best.pt')['model'])
    _,base_frame=run_performance_stage(model,classifier,data,cfg,
        make_stage('joint','joint',cfg.joint_epochs,winner['lr'],winner['blend']))
    base=cpu_state(model);trials=[];frames=[]
    options=[(0.,0.),(3e-4,0.),(1e-3,3e-4)] if cfg.profile!='debug' else [(0.,0.),(3e-4,3e-4)]
    for i,(sem,feat) in enumerate(options):
        model.load_state_dict(base);seed_all(cfg.seed+200)
        metrics,frame=run_performance_stage(model,classifier,data,cfg,
            make_stage(f'finetune_{i}','semantic',cfg.tune_epochs,5e-5,winner['blend'],sem,feat))
        trials.append(dict(index=i,semantic=sem,feature=feat,**metrics));frames.append(frame)
    chosen=choose_finetune(trials,frames,base_frame)
    if chosen is not None and chosen['score']<target_metrics(base_frame)['score']:chosen=None
    if chosen is None:model.load_state_dict(base);choice='joint'
    else:model.load_state_dict(safe_load(folder/f"finetune_{chosen['index']}"/'best.pt')['model']);choice=f"finetune_{chosen['index']}"
    write_json(dict(candidates=trials,selected=choice),folder/'finetune_selection.json')
    atomic_save(dict(model=cpu_state(model),spec=spec,selected=choice,digest=model_digest(model)),selected)
    del base,initial
    return model.eval()

_SourceContext=CalibratedContext
class LinkContext(_SourceContext):
    def raw(self,records):
        return np.c_[super().raw(records),np.asarray([r.get('link',[0.,0.]) for r in records])/10.]
    def queries(self,desc,snr,channel,cs):
        source=desc['source'] if isinstance(desc,dict) else desc
        link=desc.get('link',[0.,0.]) if isinstance(desc,dict) else [0.,0.]
        return self.transform([dict(desc=source,link=link,snr=snr,channel=channel,c=c) for c in cs])
CalibratedContext=LinkContext

@torch.inference_mode()
def pilot_observation(model,snr,channel,batch,seed):
    if getattr(model,'receiver','paper_blind')!='pilot_mmse':return None
    _,h,pn=radio_draws(batch,48,DEVICE,seed,model.pilot_symbols)
    if channel=='awgn':h=torch.stack([torch.ones(batch,1,device=DEVICE),torch.zeros(batch,1,device=DEVICE)],-1)
    n0=10.**(-float(snr)/10.)
    return h+pn*math.sqrt(n0/2.)

@torch.inference_mode()
def pilot_statistics(pilots,snr):
    if pilots is None:return [0.,0.]
    estimate=pilots.mean(1);effective=(float(snr)+10*torch.log10(estimate.square().sum(-1).clamp_min(1e-5))).clamp(-15.,30.)
    return [float(effective.mean()),float(effective.std(unbiased=False))]

@torch.inference_mode()
def collect_panels_v4(models,classifier,ds,cfg,profiles,panels,name,cs=None):
    cs=list(cfg.controller_cs if cs is None else cs);folder=Path(cfg.root)/'calibration';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.pt');records=[];completed=set()
    spec=dict(version=cfg.implementation_version,name=name,panels=panels,cs=cs,snrs=list(cfg.calibration_snrs),
        batch=cfg.controller_batch,models={k:model_digest(v) for k,v in models.items()},classifier=evaluator_signature(classifier),
        dataset_length=len(ds),profiles=profiles,link_context=cfg.link_context,seed=cfg.seed)
    if checkpoint_exists(path):
        ck=safe_load(path);assert ck['spec']==spec,'Calibration settings changed: use a new project.'
        records=ck['records'];completed={tuple(r['key']) for r in records}
    for channel in CHANNELS:
        model=models[channel]
        for snr in cfg.calibration_snrs:
            for panel in range(panels):
                seed=cfg.seed+100000*(name!='fit')+10000*CHANNELS.index(channel)+int(snr*100)+panel
                ids=panel_indices(ds,cfg.controller_batch,seed)
                x,y=next(iter(loader(Subset(ds,ids),cfg,batch=len(ids))));x=x.to(DEVICE);y=y.to(DEVICE)
                q=model.features(x,snr);desc=CalibratedContext.descriptor(q).tolist()
                link=pilot_statistics(pilot_observation(model,snr,channel,len(x),seed),snr) if cfg.link_context else [0.,0.]
                for c in cs:
                    key=(channel,float(snr),panel,int(c))
                    if key in completed:continue
                    value,noise=measured_qos(model,classifier,x,y,c,snr,channel,profiles[channel],seed,q)
                    records.append(dict(key=list(key),channel=channel,snr=float(snr),panel=panel,c=int(c),
                        desc=desc,link=link,y=value.tolist(),noise=noise.tolist()))
                atomic_save(dict(spec=spec,records=records),path)
                print(name,channel,snr,'panel',panel+1,'records',len(records),flush=True)
    pd.DataFrame([dict(channel=r['channel'],snr=r['snr'],c=r['c'],panel=r['panel'],
        pilot_snr_mean=r['link'][0],pilot_snr_std=r['link'][1],psnr=r['y'][0],accuracy=r['y'][1],delay=r['y'][2])
        for r in records]).to_csv(folder/(name+'.csv'),index=False)
    return records

class ObservableChangeDetector:
    # Uses reported nominal SNR, received-pilot statistics and prediction innovations only. No true channel label.
    def __init__(self):self.mean=None;self.last_snr=None;self.streak=0;self.innovation_streak=0
    def before(self,link,snr,has_pilots=True):
        x=np.asarray(link,dtype=float);snr_changed=self.last_snr is not None and abs(snr-self.last_snr)>=3.
        drift=self.mean is not None and has_pilots and np.max(np.abs(x-self.mean)/np.array([2.,1.]))>2.
        self.streak=self.streak+1 if drift else 0
        detected=bool(snr_changed or self.streak>=2)
        if self.mean is None or detected:self.mean=x.copy();self.streak=0
        else:self.mean=.95*self.mean+.05*x
        self.last_snr=float(snr)
        return detected
    def after(self,innovation):
        self.innovation_streak=self.innovation_streak+1 if innovation>3. else 0
        detected=self.innovation_streak>=2
        if detected:self.innovation_streak=0
        return detected
    def state(self):return dict(mean=None if self.mean is None else self.mean.tolist(),last_snr=self.last_snr,
        streak=self.streak,innovation_streak=self.innovation_streak)
    def restore(self,s):
        self.mean=None if s['mean'] is None else np.array(s['mean']);self.last_snr=s['last_snr']
        self.streak=s['streak'];self.innovation_streak=s['innovation_streak']

def condition_v4(t,rounds,scenario):
    if scenario=='paper_shift':return ('awgn' if t<rounds//4 else 'rayleigh'),15.
    if scenario=='snr_sweep':return stream_condition(t,rounds)
    raise ValueError(scenario)

@torch.inference_mode()
def episode_v4(models,classifier,ds,cfg,profiles,gp,mapper,beta,qos,noise,run,reset,scenario):
    folder=Path(cfg.root)/'controller';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{scenario}_run{run:03}_reset{int(reset)}.pt'
    spec=episode_spec(models,cfg,gp,beta,qos,run,reset,profiles)
    spec.update(scenario=scenario,classifier=evaluator_signature(classifier),link_context=cfg.link_context)
    ctrl=BoundController(gp,mapper,beta,qos,noise,cfg,profiles);detector=ObservableChangeDetector()
    rows=[];snapshots=[];pending=False
    if checkpoint_exists(path):
        ck=safe_load(path);assert ck['spec']==spec,'Controller configuration changed.'
        rows=ck['rows'];snapshots=ck['snapshots'];pending=ck['pending'];detector.restore(ck['detector'])
        ctrl.gp.X=ck['X'];ctrl.gp.Y=ck['Y'];ctrl.gp.V=ck['V'];ctrl.gp.cache=None
    for t in range(len(rows),cfg.controller_rounds):
        if pending:ctrl.reset();pending=False
        ch,snr=condition_v4(t,cfg.controller_rounds,scenario);model=models[ch];seed=cfg.seed+100000*run+t*71
        ids=panel_indices(ds,cfg.controller_batch,seed)
        x,y=next(iter(loader(Subset(ds,ids),cfg,batch=len(ids))));x=x.to(DEVICE);y=y.to(DEVICE)
        q=model.features(x,snr);pilots=pilot_observation(model,snr,ch,len(x),seed)
        tick=time.perf_counter();link=pilot_statistics(pilots,snr)
        desc=dict(source=mapper.descriptor(q),link=link if cfg.link_context else [0.,0.])
        detected=detector.before(link,snr,pilots is not None)
        decision=ctrl.decide(desc,snr,ch,t);control_ms=float((time.perf_counter()-tick)*1000.)
        value,obs_noise=measured_qos(model,classifier,x,y,decision['c'],snr,ch,profiles[ch],seed,q)
        j=decision['index'];innovation=float(np.max(np.abs(value[:2]-decision['mu'][j,:2])/
            np.sqrt(decision['var'][j,:2]+decision['obs_noise'][j,:2])))
        detected=bool(detector.after(innovation) or detected);pending=bool(reset and detected)
        ctrl.update(decision,value,obs_noise);delay=float(value[2]+control_ms/len(x))
        p_bad=bool(value[0]<qos[0]);a_bad=bool(value[1]<qos[1]);d_bad=bool(delay>qos[2])
        oracle=None;oracle_outage=None
        if cfg.oracle_every>0 and t%cfg.oracle_every==0:
            feasible=[]
            for c in cfg.controller_cs:
                z,_=measured_qos(model,classifier,x,y,c,snr,ch,profiles[ch],seed,q)
                if z[0]>=qos[0] and z[1]>=qos[1] and z[2]<=qos[2]:feasible.append(c)
            oracle=min(feasible) if feasible else None;oracle_outage=not bool(feasible)
        rows.append(dict(run=run,reset=reset,round=t+1,channel=ch,snr=snr,c=decision['c'],scenario=scenario,
            payload_ratio=decision['c']/96.,transmitted_ratio=transmitted_ratio(model,decision['c']),
            psnr=float(value[0]),accuracy=float(value[1]),profile_data_ms=float(value[2]),control_ms=control_ms,
            total_delay_estimate_ms=delay,predicted_psnr=float(decision['mu'][j,0]),predicted_accuracy=float(decision['mu'][j,1]),
            psnr_lower=float(decision['lower'][j,0]),accuracy_lower=float(decision['lower'][j,1]),safe_count=int(decision['safe'].sum()),
            selected_empirical_safe=bool(decision['safe'][j]),outage=bool(decision['outage']),reason=decision['reason'],
            psnr_violation=p_bad,accuracy_violation=a_bad,delay_violation=d_bad,any_qos_violation=p_bad or a_bad or d_bad,
            uncertified_transmission=not bool(decision['safe'][j]),paper_psnr_violation=bool(value[0]<31.),
            paper_accuracy_violation=bool(value[1]<.79),paper_delay_violation_on_this_hardware=bool(delay>5.4),
            declared_change=detected,reset_after_this_round=pending,pilot_snr_mean=link[0],pilot_snr_std=link[1],
            gp_online_observations=len(ctrl.gp.X)-len(ctrl.gp.X0),innovation=innovation,oracle_c=oracle,oracle_outage=oracle_outage))
        if run==0 and t in (0,cfg.controller_rounds//4,cfg.controller_rounds//2,cfg.controller_rounds-1):
            snapshots.append(dict(round=t+1,cs=list(cfg.controller_cs),margin=decision['margin'].tolist(),safe=decision['safe'].tolist()))
        atomic_save(dict(spec=spec,rows=rows,snapshots=snapshots,pending=pending,detector=detector.state(),
            X=ctrl.gp.X,Y=ctrl.gp.Y,V=ctrl.gp.V),path)
        if t==0 or (t+1)%10==0:print(scenario,'run',run,'reset',reset,'round',t+1,'c',decision['c'],
            'safe',int(decision['safe'].sum()),'PSNR',round(value[0],2),'acc',round(value[1],3),'outage',decision['outage'],flush=True)
    return rows,snapshots

def binomial_below_probability(p,n,threshold=.79):
    p=min(1.-1e-12,max(1e-12,float(p)));last=math.ceil(n*threshold)-1
    logs=[math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p) for k in range(last+1)]
    m=max(logs);return float(math.exp(m)*sum(math.exp(z-m) for z in logs))

def benchmark_v4(model,classifier,data,cfg):
    folder=Path(cfg.root)/'test';folder.mkdir(parents=True,exist_ok=True);path=folder/'table_ii.pt'
    cs=BENCH_CS if cfg.full_table_ii else [12,24,48];snrs=SNRS
    if cfg.profile=='debug':cs=[12,48];snrs=[10.,20.]
    spec=dict(model=model_digest(model),classifier=evaluator_signature(classifier),cs=cs,snrs=snrs,
        limit=cfg.final_test_images,repeats=cfg.test_repeats,seed=cfg.seed)
    rows=[];done=set()
    if checkpoint_exists(path):
        ck=safe_load(path);assert ck['spec']==spec,'Test evaluation settings changed: use a new project.'
        rows=ck['rows'];done={(r['channel'],r['c'],r['snr_db']) for r in rows}
    for ch in CHANNELS:
        for c in cs:
            for snr in snrs:
                if (ch,c,float(snr)) in done:continue
                frame=evaluate_grid(model,classifier,data['test'],cfg,ch,cfg.test_repeats,cfg.final_test_images,[c],[snr])
                row=frame.to_dict('records')[0];row['transmitted_ratio']=transmitted_ratio(model,c)
                rows.append(row);atomic_save(dict(spec=spec,rows=rows),path)
                pd.DataFrame(rows).to_csv(folder/'table_ii.csv',index=False)
                print('Test',ch,'c',c,'SNR',snr,'PSNR',round(row['mean_image_psnr_db'],3),'acc',round(row['accuracy'],4),flush=True)
    result=pd.DataFrame(rows);result.to_csv(folder/'table_ii.csv',index=False)
    return result

def clean_test_accuracy_v4(classifier,data,cfg):
    folder=Path(cfg.root)/'test';folder.mkdir(parents=True,exist_ok=True);path=folder/'clean_classifier.pt'
    spec=dict(classifier=evaluator_signature(classifier),images=len(data['test']))
    if checkpoint_exists(path):
        ck=safe_load(path);assert ck['spec']==spec,'Clean classifier test inputs changed.'
        return ck['accuracy']
    accuracy=classifier_accuracy(classifier,data['test'],cfg)
    atomic_save(dict(spec=spec,accuracy=accuracy),path)
    return accuracy

def plot_benchmark_v4(grid,cfg):
    folder=Path(cfg.root)/'figures';folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for j,ch in enumerate(CHANNELS):
        for c,frame in grid[grid.channel==ch].groupby('c'):
            axes[0,j].plot(frame.snr_db,frame.mean_image_psnr_db,'o-',label=f'c={c}')
            axes[1,j].plot(frame.snr_db,frame.accuracy*100,'o-',label=f'c={c}')
            if c in BENCH_CS:
                k=BENCH_CS.index(c);axes[0,j].plot(SNRS,PAPER_PSNR[ch][k],'--',alpha=.4)
                axes[1,j].plot(SNRS,np.array(PAPER_ACC[ch][k])*100,'--',alpha=.4)
        axes[0,j].set_title(ch+' | dashed: paper numerical reference')
    for ax in axes.flat:ax.grid(alpha=.2);ax.legend()
    axes[0,0].set_ylabel('PSNR (dB)');axes[1,0].set_ylabel('Accuracy (%)')
    fig.tight_layout();fig.savefig(folder/'table_ii.png',dpi=150);render_plot();plt.close(fig)

def preflight_v4(cfg):
    if cfg.profile!='research':return
    def trial():
        model=PerformanceJSCC(cfg).to(DEVICE);x=torch.rand(cfg.batch,3,32,32,device=DEVICE)
        torch.cuda.reset_peak_memory_stats()
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast('cuda',dtype=dtype,enabled=cfg.amp):loss=F.mse_loss(model(x,48,15.,'rayleigh').float(),x)
        loss.backward();assert torch.isfinite(loss)
        return torch.cuda.max_memory_allocated()/torch.cuda.get_device_properties(0).total_memory
    while True:
        oom=False
        try:fraction=trial()
        except torch.cuda.OutOfMemoryError:oom=True;fraction=1.
        torch.cuda.empty_cache()
        if not oom and fraction<.75:print('GPU preflight passed, micro batch',cfg.batch);return
        if cfg.batch<=4:
            if oom:raise RuntimeError('Insufficient GPU memory at micro batch 4.')
            return
        cfg.batch=max(4,cfg.batch//2);print('Reducing micro batch:',cfg.batch)

def run_v4(cfg):
    root=Path(cfg.root);root.mkdir(parents=True,exist_ok=True);seed_all(cfg.seed)
    settings=performance_spec(cfg);path=root/'training_settings.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==settings,'Training settings changed: use a new project.'
    write_json(settings,path);write_json(asdict(cfg),root/'config.json')
    write_json(dict(torch=str(torch.__version__),torchvision=str(torchvision.__version__),python=sys.version,
        gpu=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else None),root/'environment.json')
    data=get_data(cfg);classifier,clean=select_evaluator(data,cfg)
    if cfg.profile=='research' and clean<.65:raise RuntimeError('Fix the classifier first: clean validation accuracy <65%.')
    model=train_performance(data,classifier,cfg);models={ch:model for ch in CHANNELS}
    validation,metrics=performance_panel(model,classifier,data,cfg);validation.to_csv(root/'selected_validation.csv',index=False)
    write_json(metrics,root/'selected_validation_metrics.json');print('Selected model validation:',metrics)
    profiles=stable_profiles(models,data,cfg)
    half=len(data['gp_cal'])//2;cal_ds=Subset(data['gp_cal'],range(half));qos_ds=Subset(data['gp_cal'],range(half,len(data['gp_cal'])))
    fit=collect_panels_v4(models,classifier,data['gp_fit'],cfg,profiles,cfg.fit_panels,'fit')
    cal=collect_panels_v4(models,classifier,cal_ds,cfg,profiles,cfg.cal_panels,'interval')
    qrecords=collect_panels_v4(models,classifier,qos_ds,cfg,profiles,1 if cfg.profile=='debug' else 12,'qos',cs=[48])
    torch.set_num_threads(min(4,torch.get_num_threads()))
    gp,mapper,beta,diagnostic_qos,noise,diagnostics=prepare_calibrated_bayes(fit,cal,qrecords,cfg,profiles)
    primary_qos=np.array([cfg.primary_psnr,cfg.primary_accuracy,diagnostic_qos[2]])
    thresholds={'paper_quality':primary_qos,'calibrated_diagnostic':diagnostic_qos}
    write_json({k:dict(psnr=float(v[0]),accuracy=float(v[1]),hardware_delay_ms=float(v[2])) for k,v in thresholds.items()},root/'thresholds.json')
    # All selection, calibration and threshold freezing are complete before the first test measurement.
    clean_test=clean_test_accuracy_v4(classifier,data,cfg)
    grid=benchmark_v4(model,classifier,data,cfg);all_rows=[];summaries=[]
    for label,qos in thresholds.items():
        for scenario in cfg.scenarios:
            study_cfg=copy.copy(cfg);study_cfg.root=str(root/'studies'/label/scenario);Path(study_cfg.root).mkdir(parents=True,exist_ok=True)
            rows=[];snaps=[]
            for run in range(cfg.controller_runs):
                for reset in (True,False):
                    r,s=episode_v4(models,classifier,data['test'],study_cfg,profiles,gp,mapper,beta,qos,noise,run,reset,scenario)
                    rows.extend(r)
                    if run==0 and reset:snaps=s
            frame=pd.DataFrame(rows);frame['study']=label;frame.to_csv(Path(study_cfg.root)/'controller.csv',index=False)
            summary=summarize_controller(frame,study_cfg);summary['study']=label;summary['scenario']=scenario
            summaries.append(summary);all_rows.append(frame);show_v3(frame,snaps,pd.DataFrame(),qos,study_cfg)
    controller=pd.concat(all_rows,ignore_index=True);summary=pd.concat(summaries,ignore_index=True)
    controller.to_csv(root/'controller.csv',index=False);summary.to_csv(root/'controller_summary.csv',index=False)
    audit=dict(profile=cfg.profile,exact_paper_reproduction=False,synthetic_debug=cfg.profile=='debug',
        table_ii_numerical_targets_met=bool(cfg.profile=='research' and cfg.full_table_ii and
            len(data['test'])==10000 and cfg.final_test_images>=10000 and cfg.test_repeats>=3 and
            (grid.psnr_gap_db>=-.3).all() and (grid.accuracy_gap>=-.01).all()),
        mean_psnr_gap_db=float(grid.psnr_gap_db.dropna().mean()),worst_psnr_gap_db=float(grid.psnr_gap_db.dropna().min()),
        mean_accuracy_gap_pp=float(100*grid.accuracy_gap.dropna().mean()),
        clean_validation_accuracy=clean,clean_test_accuracy=clean_test,clean_test_images=len(data['test']),
        evaluator_policy=classifier.policy,controller_batch=cfg.controller_batch,
        additional_pilots=cfg.pilot_symbols if cfg.receiver=='pilot_mmse' else 0,
        primary_quality_thresholds=[cfg.primary_psnr,cfg.primary_accuracy],delay_threshold_source='hardware profile; paper 5.4 ms separately recorded',
        controller_has_true_h=False,controller_has_true_channel_label=cfg.known_channel_context,
        diagnostic_success_is_paper_reproduction=False,test_images=cfg.final_test_images,test_repeats=cfg.test_repeats,
        scope=cfg.scope)
    write_json(audit,root/'experiment_audit.json')
    approximation=[dict(batch=b,p=clean,accuracy_threshold=.79,independent_bernoulli_violation_probability=binomial_below_probability(clean,b)) for b in (64,128,256)]
    write_json(approximation,root/'batch_noise_approximation.json')
    # Draw the measured benchmark once, separate from the four control-study plots.
    plot_benchmark_v4(grid,cfg)
    print('Results/checkpoints:',root);print(json.dumps(audit,indent=2))
    return dict(controller=controller,summary=summary,grid=grid,audit=audit,diagnostics=diagnostics)

def run_v3_checks(root):
    passed=[]
    def check(condition,name):
        if not condition: raise AssertionError(name)
        passed.append(name)
    cfg=configure_v3(V3Config(profile='debug',root=str(Path(root)/'checks')))
    model=RobustSlimmableJSCC(cfg).to(DEVICE)
    x=torch.rand(2,3,32,32,device=DEVICE)
    with torch.no_grad():
        for c in CS:
            z=model.encode(model.features(x,15.),c,15.)
            check(tuple(z.shape)==(2,c,8,8),f'latent shape c={c}')
            energy=z.flatten(1).square().sum(1)/(32*c)
            check(bool(torch.allclose(energy,torch.ones_like(energy),atol=2e-5)),f'complex energy c={c}')
        for ch in CHANNELS:
            for c in (6,12,24,48):
                rec=model(x,c,15.,ch)
                check(tuple(rec.shape)==tuple(x.shape) and bool(torch.isfinite(rec).all()),f'finite decode {ch} c={c}')
        z=power_normalize(torch.randn(4,12,8,8,device=DEVICE))
        h=torch.tensor([0.,1.],device=DEVICE).reshape(1,1,2).expand(4,1,2)
        eq,_,_=receive_with_pilots(z,100.,'rayleigh',16,noise=torch.zeros(4,384,2,device=DEVICE),
            h=h,pilot_noise=torch.zeros(4,16,2,device=DEVICE))
        check(float((z-eq).abs().max())<1e-5,'pilot estimator removes 90-degree rotation without true CSI in decoder')
        b=2000; zz=torch.zeros(b,6,8,8,device=DEVICE)
        hh=torch.tensor([1.,0.],device=DEVICE).reshape(1,1,2).expand(b,1,2)
        _,_,estimate=receive_with_pilots(zz,10.,'rayleigh',16,h=hh)
        error=(estimate-hh).square().sum(-1).mean().item()
        check(abs(error/(.1/16)-1.)<.12,'pilot LS error variance N0/P')
    model.zero_grad(); model(x,6,15.,'awgn').square().mean().backward()
    check(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),'finite small-width backward')
    check(bool((model.enc[-1].conv.weight.grad[6:]==0).all()),'inactive latent filters receive no gradient')
    check(abs(transmitted_ratio(model,6)-((32*6+16)/3072.))<1e-12,'pilot overhead counted in transmitted rate')
    # A functional controller test uses an explicit analytic environment, not CIFAR or paper measurements.
    xx=[]; yy=[]
    for ch in (0,1):
        for snr in (5.,10.,15.,20.):
            for c in (12,24,32,40,48):
                xx.append([snr/10.,c/48.,ch]); yy.append([25+.4*snr+.1*c-1.5*ch,
                    .5+.006*c+.008*snr-.05*ch,.5+.03*c])
    yy=np.asarray(yy); gp=MeasuredGP(xx,yy,np.tile([.04,.0001,.0001],(len(xx),1))).fit(15)
    class TestMap:
        def queries(self,desc,snr,channel,cs):
            return np.array([[snr/10.,c/48.,float(channel=='rayleigh')] for c in cs])
    cfg.controller_cs=(12,24,32,40,48)
    profiles={ch:{str(c):dict(mean_ms=.5+.03*c,p95_ms=.6+.03*c,std_ms=.01) for c in cfg.controller_cs} for ch in CHANNELS}
    ctrl=BoundController(gp,TestMap(),np.array([2.,2.,2.]),np.array([31.,.55,5.]),np.array([.04,.0001,.0001]),cfg,profiles)
    # B=64 is needed for the intended batch accuracy experiment, not the debug batch of four.
    cfg.controller_batch=64
    d1=ctrl.decide(None,20.,'awgn',0); d2=ctrl.decide(None,10.,'rayleigh',1)
    check(not d1['outage'] and not d2['outage'],'known feasible analytic environment has safe candidates')
    check(d1['c']<d2['c'],'GP controller increases rate in the more difficult environment')
    point=d2['X'][d2['index']]; _,before=ctrl.gp.predict(point[None,:]); n=len(ctrl.gp.X)
    value=np.array([25+4+.1*d2['c']-1.5,.5+.006*d2['c']+.08-.05,.5+.03*d2['c']])
    ctrl.update(d2,value,[.04,.0001,.0001]); _,after=ctrl.gp.predict(point[None,:])
    check(len(ctrl.gp.X)==n+1 and bool((after<=before+1e-10).all()),'selected observation updates GP and reduces latent variance')
    ctrl.reset(); check(len(ctrl.gp.X)==len(gp.X0),'reset clears online history and preserves offline prior')
    ctrl.qos=np.array([70.,.99,1.]); bad=ctrl.decide(None,10.,'rayleigh',2)
    check(bad['outage'] and not bad['safe'].any() and bad['reason']=='outage_uncertified_max_rate','infeasible QoS is explicitly flagged')
    write_json(dict(passed=passed,count=len(passed),synthetic_functional_test=True,
        functional_rates=[d1['c'],d2['c']],long_training_verified=False),Path(root)/'debug_checks.json')
    print('v3 checks passed:',len(passed),'| analytic GP test rates:',d1['c'],'->',d2['c'])
    return passed

def gpu_preflight_v3(cfg):
    if cfg.profile!='research' or cfg.mode=='repair_v2': return
    while True:
        net=RobustSlimmableJSCC(cfg).to(DEVICE)
        try:
            x=torch.rand(cfg.batch,3,32,32,device=DEVICE)
            with torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,enabled=cfg.amp):
                loss=F.mse_loss(net(x,48,15.,'rayleigh').float(),x)
            loss.backward(); assert torch.isfinite(loss)
            print('GPU preflight passed. micro batch:',cfg.batch,'effective batch:',cfg.effective_batch)
            del net,x,loss; torch.cuda.empty_cache(); return
        except torch.cuda.OutOfMemoryError:
            del net; torch.cuda.empty_cache()
            if cfg.batch<=4: raise RuntimeError('GPU memory is insufficient even at micro batch=4.')
            cfg.batch=max(4,cfg.batch//2); print('Reducing micro batch after OOM:',cfg.batch)
INTERACTIVE_PLOTS=False

def render_plot():
    if INTERACTIVE_PLOTS:plt.show()
    else:plt.close(plt.gcf())

def server_config(args):
    paths=resolve_server_paths(args)
    cfg=V4Config(profile=args.profile,root=str(paths['root']),legacy_root=str(paths['legacy']),
        cifar100_path=str(args.data.expanduser()),cifar_cache_root=str(paths['cache']),
        receiver=args.receiver,batch=args.micro_batch,controller_batch=args.controller_batch,
        controller_runs=args.controller_runs,controller_rounds=args.controller_rounds,
        tta_search=not args.no_tta,link_context=not args.no_pilot_context,
        known_channel_context=args.known_channel_context,full_table_ii=not args.preview_table,
        final_test_images=args.test_images,test_repeats=args.test_repeats,workers=args.workers)
    cfg=install_fast_runtime(args,configure_v4(cfg,args.budget))
    return cfg,paths

def verify_torch_device(args,selection):
    torch.set_num_threads(args.cpu_threads)
    if args.profile=='debug':
        if DEVICE.type!='cpu':raise RuntimeError('CPU debug expected. Restart the process/kernel before changing GPU selection.')
        return dict(device='cpu',torch=str(torch.__version__),torchvision=str(torchvision.__version__))
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable. Use an H200-compatible CUDA build of torch/torchvision, not CPU-only PyTorch.')
    if torch.cuda.device_count()!=1:raise RuntimeError('Expected exactly one visible GPU; GPU mask was not applied before torch initialization.')
    torch.cuda.set_device(0)
    name=torch.cuda.get_device_name(0)
    if args.expected_gpu and args.expected_gpu.lower() not in name.lower():raise RuntimeError('PyTorch GPU model does not match --expected-gpu: '+name)
    info=dict(selection,torch=str(torch.__version__),torchvision=str(torchvision.__version__),
        torch_cuda=str(torch.version.cuda),bf16_supported=bool(torch.cuda.is_bf16_supported()),
        vram_gib=float(torch.cuda.get_device_properties(0).total_memory/2**30),device='cuda:0')
    print(f"Physical GPU {selection['physical_index']} [{selection['uuid']}] -> logical cuda:0: {name}")
    return info

def run_server(args,selection):
    info=verify_torch_device(args,selection);cfg,paths=server_config(args);root=paths['root'];root.mkdir(parents=True,exist_ok=True)
    with server_run_lock(root),server_log(root):
        write_json(info,root/('server_environment_'+time.strftime('%Y%m%d_%H%M%S')+'.json'))
        write_json({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},root/'server_arguments.json')
        print('Project:',paths['project'],'\nDataset:',args.data,'\nCache:',paths['cache'],'\nCheckpoints/results:',root)
        print('Optional copied v2 weights:',paths['legacy'])
        if not checkpoint_exists(paths['legacy']/'classifier'/'best.pt'):
            print('No copied v2 classifier found: the classifier will be trained locally and resumed from this run directory.')
        if not args.skip_checks:run_v3_checks(root)
        seed_all(cfg.seed)
        data_info=None
        if args.profile=='research':
            data_root=prepare_cifar100(cfg)
            # Verify canonical payload counts as well as MD5 before starting a multi-day training run.
            train_set=datasets.CIFAR100(str(data_root),train=True,download=False)
            test_set=datasets.CIFAR100(str(data_root),train=False,download=False)
            if len(train_set)!=50000 or len(test_set)!=10000:raise RuntimeError('Expected CIFAR-100 50,000/10,000 examples.')
            data_info=dict(train_images=len(train_set),test_images=len(test_set),root=str(data_root))
            del train_set,test_set
        if args.classifier_benchmark:
            seed_all(cfg.seed)
            return benchmark_classifier(get_data(cfg),cfg,args)
        preflight_v4(cfg);seed_all(cfg.seed)
        atomic_save(dict(probe=torch.tensor([2,200])),root/'checkpoint_write_probe.pt')
        assert safe_load(root/'checkpoint_write_probe.pt')['probe'].tolist()==[2,200]
        write_json(dict(status='passed',device=info,data=data_info,micro_batch=cfg.batch,effective_batch=cfg.effective_batch,
            full_training_completed=False),root/'server_preflight.json')
        print('Server preflight passed. micro batch:',cfg.batch,'effective batch:',cfg.effective_batch,flush=True)
        if args.preflight_only:return dict(preflight_only=True,root=str(root))
        return run_v4(cfg)


def classifier_runtime(cfg):
    cuda=DEVICE.type=='cuda'
    amp=cuda and cfg.profile=='research' and getattr(cfg,'classifier_precision','bf16')=='bf16'
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 is unavailable. Use --classifier-precision fp32.')
    batch=getattr(cfg,'classifier_batch',512) or cfg.batch
    evaluate=getattr(cfg,'classifier_eval_batch',512) or batch
    if cfg.profile=='debug':batch=evaluate=cfg.batch
    return dict(batch=batch,eval_batch=evaluate,amp=amp,
                channels_last=cuda and getattr(cfg,'classifier_channels_last',True),
                log_steps=max(1,getattr(cfg,'classifier_log_steps',20)))


def classifier_transfer(x,y,settings):
    fmt=torch.channels_last if settings['channels_last'] else torch.contiguous_format
    return (x.to(DEVICE,non_blocking=True,memory_format=fmt),y.to(DEVICE,non_blocking=True))


def classifier_step(net,ema,opt,x,y,cfg,settings):
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=DEVICE.type,dtype=torch.bfloat16,enabled=settings['amp']):
        if cfg.classifier_mixup and cfg.profile=='research':
            order=torch.randperm(len(x),device=DEVICE);lam=float(np.random.beta(.2,.2))
            logits=net(lam*x+(1-lam)*x[order])
            loss=lam*F.cross_entropy(logits,y,label_smoothing=.05)+(1-lam)*F.cross_entropy(logits,y[order],label_smoothing=.05)
        else:loss=F.cross_entropy(net(x),y,label_smoothing=.1)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.,foreach=True)
    opt.step();ema.update(net)
    return loss.detach(),torch.isfinite(loss.detach()) & torch.isfinite(norm)


def benchmark_classifier(data,cfg,args):
    # Real CIFAR batches, including data loading, augmentation, backward, SGD and EMA.
    # Each trial has private weights/optimizer: existing checkpoints are only read.
    folder=Path(cfg.root)/'classifier';last=folder/'last.pt'
    checkpoint=safe_load(last) if checkpoint_exists(last) else None
    initial_rng=rng_state();rows=[]
    base=classifier_runtime(cfg)
    cases=[('baseline_fp32',dict(base,batch=cfg.batch,amp=False,channels_last=False))]
    candidates=[int(x) for x in args.benchmark_batches.split(',') if x.strip()]
    if not candidates or min(candidates)<1:raise ValueError('Positive --benchmark-batches are required.')
    if cfg.profile=='debug':candidates=[cfg.batch]
    cases.extend((f'fast_batch_{batch}',dict(base,batch=batch)) for batch in candidates)
    for name,settings in cases:
        restore_rng(initial_rng);net=Classifier(cfg.profile=='debug').to(DEVICE)
        if checkpoint:net.load_state_dict(checkpoint['model'])
        if settings['channels_last']:net=net.to(memory_format=torch.channels_last)
        net.train();ema=EMA(net);ema.foreach=name!='baseline_fp32'
        opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=5e-4,nesterov=True,foreach=True)
        dl=loader(data.get('classifier_train',data['train']),cfg,shuffle=True,batch=settings['batch']);it=iter(dl)
        def step():
            nonlocal it
            try:x,y=next(it)
            except StopIteration:it=iter(dl);x,y=next(it)
            x,y=classifier_transfer(x,y,settings)
            loss,finite=classifier_step(net,ema,opt,x,y,cfg,settings)
            if name=='baseline_fp32':loss.item();bool(finite)
            return len(x),finite
        finite=torch.ones((),device=DEVICE,dtype=torch.bool)
        sampler=None;row=dict(name=name,status='failed',batch=settings['batch'])
        try:
            for _ in range(args.benchmark_warmup):_,ok=step();finite.logical_and_(ok)
            if DEVICE.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            if DEVICE.type=='cuda':
                sampler=subprocess.Popen(['nvidia-smi','--id='+str(args.gpu),
                    '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw',
                    '--format=csv,noheader,nounits','--loop-ms=500'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            start=time.perf_counter();count=0
            for _ in range(args.benchmark_steps):n,ok=step();count+=n;finite.logical_and_(ok)
            if DEVICE.type=='cuda':torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            if not bool(finite):raise FloatingPointError('Benchmark encountered non-finite loss or gradients.')
            row=dict(name=name,status='passed',batch=settings['batch'],precision='bf16' if settings['amp'] else 'fp32',
                     channels_last=settings['channels_last'],images=count,seconds=seconds,images_per_second=count/seconds,
                     peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if DEVICE.type=='cuda' else 0.)
        except torch.cuda.OutOfMemoryError:
            row=dict(name=name,status='out_of_memory',batch=settings['batch'])
        finally:
            if sampler is not None:
                sampler.terminate()
                try:raw,err=sampler.communicate(timeout=5)
                except subprocess.TimeoutExpired:sampler.kill();raw,err=sampler.communicate()
                (Path(cfg.root)/f'benchmark_{name}_gpu.csv').write_text(raw,encoding='utf-8')
                samples=[]
                for line in raw.splitlines():
                    try:
                        cells=next(csv.reader([line]));samples.append([float(cells[1]),float(cells[2]),float(cells[3])])
                    except (ValueError,IndexError):pass
                row['gpu_samples']=len(samples)
                if samples:
                    row['sampled_mean_gpu_util_percent']=sum(s[0] for s in samples)/len(samples)
                    row['sampled_mean_power_watts']=sum(s[2] for s in samples)/len(samples)
            del it,dl,opt,ema,net
            if DEVICE.type=='cuda':torch.cuda.empty_cache()
        rows.append(row);print('CLASSIFIER_BENCHMARK',json.dumps(row),flush=True)
    restore_rng(initial_rng)
    baseline=rows[0].get('images_per_second')
    for row in rows:
        if baseline and row['status']=='passed':row['speedup_vs_baseline']=row['images_per_second']/baseline
        print('BENCHMARK_SUMMARY',json.dumps(row),flush=True)
    passed=[row for row in rows[1:] if row['status']=='passed']
    result=dict(device=str(DEVICE),synthetic=cfg.profile=='debug',checkpoint_read_only=True,
                checkpoint=str(last) if checkpoint else None,workers=cfg.workers,
                steps=args.benchmark_steps,warmup=args.benchmark_warmup,rows=rows,
                recommended_batch=max(passed,key=lambda r:r['images_per_second'])['batch'] if passed else None)
    write_json(result,Path(cfg.root)/'classifier_benchmark.json')
    print('Recommended classifier batch:',result['recommended_batch'],flush=True)
    return result


def install_fast_runtime(args,cfg):
    cfg.classifier_batch=args.classifier_batch;cfg.classifier_eval_batch=args.classifier_eval_batch
    cfg.classifier_precision=args.classifier_precision;cfg.classifier_channels_last=args.classifier_channels_last
    cfg.classifier_log_steps=args.classifier_log_steps;cfg.prefetch_factor=args.prefetch_factor
    if min(cfg.classifier_batch,cfg.classifier_eval_batch)<0 or cfg.prefetch_factor<1 or cfg.classifier_log_steps<1:
        raise ValueError('Invalid classifier batch/prefetch/log settings.')
    if args.benchmark_steps<1 or args.benchmark_warmup<0:raise ValueError('Invalid benchmark steps.')
    if args.classifier_batch_from_benchmark:
        path=Path(cfg.root)/'classifier_benchmark.json'
        result=json.loads(path.read_text(encoding='utf-8'))
        batch=result.get('recommended_batch')
        if result.get('device')!='cuda' or result.get('synthetic') or not isinstance(batch,int) or batch<1:
            raise ValueError('A successful real-CIFAR CUDA benchmark is required: '+str(path))
        cfg.classifier_batch=batch
        print('Using measured classifier batch:',batch,'from',path,flush=True)
    if DEVICE.type=='cuda':torch.backends.cudnn.benchmark=args.cudnn_benchmark
    return cfg



STOP_REQUESTED=False
def request_stop(signum,frame):
    global STOP_REQUESTED
    if STOP_REQUESTED:raise KeyboardInterrupt('Second stop signal: latest completed checkpoint remains available.')
    STOP_REQUESTED=True
    print('Stop requested. Classifier will finish and save the current epoch. A second signal stops immediately.',flush=True)




"""Execute after the H200 fast definitions; conservative V5 classifier training.

The CIFAR ResNet-50 architecture is unchanged. Training uses a fixed .1 maximum
SGD LR, a five-epoch linear warmup, then cosine decay. Batch scaling never raises
the LR automatically. Optional clean-train BN recalibration is selected only on
the held-out neural-validation split; test and BO cohorts are never consulted.
"""


CLASSIFIER_PROTOCOL_V5 = 'v5_warmup_cosine_clean_bn_1'


def classifier_protocol_v5(cfg):
    warmup = 0 if cfg.profile == 'debug' else int(getattr(cfg, 'classifier_warmup_epochs', 5))
    epochs = int(cfg.classifier_epochs)
    extra = int(cfg.classifier_extra_epochs)
    if epochs < 1 or extra < 0 or warmup < 0:
        raise ValueError('Invalid V5 classifier epoch budget')
    warmup = min(warmup, max(0, epochs - 1))
    return dict(version=CLASSIFIER_PROTOCOL_V5, epochs=epochs, extra_epochs=extra,
                warmup_epochs=warmup, max_lr=.1, initial_lr=.01, min_lr=1e-5,
                extra_lr=.01, extra_min_lr=1e-6,
                momentum=.9, weight_decay=5e-4, nesterov=True,
                mixup=bool(cfg.classifier_mixup))


def classifier_lr_v5(epoch, protocol):
    """Epoch-indexed schedule, independent of restart and DataLoader length."""
    epoch = int(epoch)
    if epoch < 0:
        raise ValueError('Epoch must be nonnegative')
    warmup = protocol['warmup_epochs']
    base_epochs = protocol['epochs']
    if epoch < warmup:
        fraction = epoch / max(1, warmup - 1)
        return protocol['initial_lr'] + fraction * (protocol['max_lr'] - protocol['initial_lr'])
    if epoch < base_epochs:
        fraction = (epoch - warmup) / max(1, base_epochs - warmup - 1)
        high, low = protocol['max_lr'], protocol['min_lr']
    else:
        fraction = (epoch - base_epochs) / max(1, protocol['extra_epochs'] - 1)
        high, low = protocol['extra_lr'], protocol['extra_min_lr']
    fraction = min(1., max(0., fraction))
    return low + .5 * (high - low) * (1. + math.cos(math.pi * fraction))


class V5ClassifierSchedule:
    """Explicit epoch state avoids warmup/extra-phase scheduler-resume ambiguity."""
    def __init__(self, optimizer, protocol):
        self.optimizer = optimizer
        self.protocol = dict(protocol)
        self.next_epoch = 0
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.next_epoch = int(epoch)
        lr = classifier_lr_v5(epoch, self.protocol)
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        return lr

    def step(self):
        self.set_epoch(self.next_epoch + 1)

    def state_dict(self):
        return dict(protocol=dict(self.protocol), next_epoch=self.next_epoch)

    def load_state_dict(self, state):
        if state['protocol'] != self.protocol:
            raise ValueError('Classifier LR protocol changed; use a new experiment root')
        self.set_epoch(state['next_epoch'])

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]


@torch.no_grad()
def recalibrate_classifier_bn_v5(net, data, cfg, max_batches=100):
    """Update running statistics on plain TRAIN images, with all weights fixed."""
    modules = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
               and m.track_running_stats]
    if not modules or max_batches < 1:
        return dict(applied=False, reason='no_batch_norm_or_disabled', images=0, batches=0)
    ds = training_plain_data(data)  # Explicitly replaces ImageSubset augmentation with ToTensor.
    settings = classifier_runtime(cfg)
    previous_modes = {m: m.training for m in net.modules()}
    momenta = {m: m.momentum for m in modules}
    saved_rng = rng_state()
    seen = batches = 0
    try:
        net.eval()  # Keep dropout and other training-only modules disabled.
        for module in modules:
            module.reset_running_stats()
            module.momentum = None
            module.train()
        # Deterministic, main-process iterator avoids random training augmentation
        # and does not create persistent workers for this single calibration pass.
        plain_loader = DataLoader(ds, batch_size=settings['eval_batch'], shuffle=False,
                                 num_workers=0, pin_memory=DEVICE.type == 'cuda',
                                 generator=torch.Generator().manual_seed(cfg.seed + 509))
        for x, y in plain_loader:
            x, _ = classifier_transfer(x, y, settings)
            net(x)  # FP32, matching the classifier's validation/inference policy.
            seen += len(x)
            batches += 1
            if batches >= max_batches:
                break
        if not seen:
            raise ValueError('No clean train images available for BN recalibration')
        for module in modules:
            if not torch.isfinite(module.running_mean).all() or not torch.isfinite(module.running_var).all():
                raise FloatingPointError('Nonfinite BN statistics after clean-train recalibration')
    finally:
        for module, momentum in momenta.items():
            module.momentum = momentum
        for module, mode in previous_modes.items():
            module.training = mode
        restore_rng(saved_rng)
    return dict(applied=True, images=seen, batches=batches, split='neural_train_plain',
                max_batches=int(max_batches), precision='fp32', source_augmentation=False)


def select_classifier_bn_v5(net, data, cfg, folder):
    """Keep best.pt only when a clean-train BN pass improves held-out validation."""
    best_path = Path(folder) / 'best.pt'
    selected_path = Path(folder) / 'bn_selection.pt'
    before = model_digest(net)
    limit = 0 if cfg.profile == 'debug' else int(getattr(cfg, 'classifier_bn_batches', 100))
    signature = dict(protocol=CLASSIFIER_PROTOCOL_V5, starting_weights=before, limit=limit,
                     validation_images=len(data['val']), train_images=len(data['train']))
    if checkpoint_exists(selected_path):
        saved = safe_load(selected_path)
        # best.pt can already contain the accepted recalibrated weights on reentry.
        same_policy = all(saved['spec'].get(k) == signature[k] for k in
                          ('protocol', 'limit', 'validation_images', 'train_images'))
        if saved['spec'] == signature or (same_policy and saved.get('selected_digest') == before):
            print('Reused classifier BN selection:', saved['report'], flush=True)
            return saved['report']
    original = cpu_state(net)
    original_acc = classifier_accuracy(net, data['val'], cfg)
    report = recalibrate_classifier_bn_v5(net, data, cfg, limit)
    recalibrated_acc = classifier_accuracy(net, data['val'], cfg) if report['applied'] else original_acc
    accepted = bool(report['applied'] and recalibrated_acc > original_acc)
    if not accepted:
        net.load_state_dict(original)
    selected_acc = recalibrated_acc if accepted else original_acc
    report.update(original_val_accuracy=original_acc, recalibrated_val_accuracy=recalibrated_acc,
                  selected_val_accuracy=selected_acc, selected='clean_train_bn' if accepted else 'original_ema',
                  selection_split='neural_validation', test_used=False)
    if accepted:
        atomic_save(dict(model=cpu_state(net), val_accuracy=selected_acc,
                         protocol=CLASSIFIER_PROTOCOL_V5, bn_selection=report), best_path)
    atomic_save(dict(spec=signature, selected_digest=model_digest(net), report=report), selected_path)
    write_json(report, Path(folder) / 'bn_selection.json')
    print('Classifier BN validation selection:', json.dumps(report), flush=True)
    return report


def train_classifier(data, cfg):
    settings = classifier_runtime(cfg)
    protocol = classifier_protocol_v5(cfg)
    net = Classifier(cfg.profile == 'debug').to(DEVICE)
    if settings['channels_last']:
        net = net.to(memory_format=torch.channels_last)
    folder = Path(cfg.root) / 'classifier'
    folder.mkdir(parents=True, exist_ok=True)
    last, best = folder / 'last.pt', folder / 'best.pt'
    opt = torch.optim.SGD(net.parameters(), lr=protocol['max_lr'], momentum=protocol['momentum'],
                          weight_decay=protocol['weight_decay'], nesterov=True, foreach=True)
    schedule = V5ClassifierSchedule(opt, protocol)
    ema = EMA(net, decay=.999)
    start, best_acc = 0, -1.
    reference_batch = max(1, cfg.batch)
    if checkpoint_exists(last):
        ck = safe_load(last)
        if ck.get('protocol') != protocol:
            raise ValueError('Classifier checkpoint uses another LR protocol; use a new V5 experiment root')
        net.load_state_dict(ck['model'])
        ema.model.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['optimizer'])
        for group in opt.param_groups:
            group['foreach'] = True
        schedule.load_state_dict(ck['scheduler'])
        start, best_acc = ck['epoch'] + 1, ck['best_acc']
        if schedule.next_epoch != start:
            raise ValueError('Classifier epoch/scheduler cursor mismatch')
        reference_batch = ck['ema_reference_batch']
        restore_rng(ck['rng'])
        print('Resume V5 classifier: completed epochs=', start, 'next epoch=', start + 1, flush=True)
    runtime = dict(settings, precision='bf16' if settings['amp'] else 'fp32', validation_precision='fp32',
                   protocol=protocol, resumed_completed_epochs=start, ema_reference_batch=reference_batch,
                   workers=cfg.workers, prefetch_factor=getattr(cfg, 'prefetch_factor', 4))
    write_json(runtime, folder / 'fast_runtime.json')
    print('V5 classifier runtime:', json.dumps(runtime), flush=True)
    train_loader = loader(data.get('classifier_train', data['train']), cfg, shuffle=True, batch=settings['batch'])
    val_loader = loader(data['val'], cfg, batch=settings['eval_batch'])
    total_budget = protocol['epochs'] + protocol['extra_epochs']
    for epoch in range(start, total_budget):
        if epoch >= protocol['epochs'] and best_acc >= cfg.classifier_clean_gate:
            break
        used_lr = schedule.set_epoch(epoch)
        net.train()
        loss_sum = torch.zeros((), device=DEVICE)
        finite = torch.ones((), device=DEVICE, dtype=torch.bool)
        n = 0
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        began = interval = time.perf_counter()
        interval_n = 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = classifier_transfer(x, y, settings)
            ema.decay = .999 ** (len(x) / reference_batch)
            loss, ok = classifier_step(net, ema, opt, x, y, cfg, settings)
            loss_sum.add_(loss * len(x)); finite.logical_and_(ok); n += len(x)
            if step % settings['log_steps'] == 0 or step == len(train_loader):
                mean_loss = (loss_sum / max(n, 1)).item()
                if not bool(finite):
                    raise FloatingPointError('Nonfinite V5 classifier loss/gradient')
                now = time.perf_counter()
                print(f'classifier progress epoch={epoch+1} step={step}/{len(train_loader)} '
                      f'loss={mean_loss:.4f} images/s={(n-interval_n)/max(now-interval,1e-9):.1f}', flush=True)
                interval, interval_n = now, n
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - began
        mean_loss = (loss_sum / max(n, 1)).item()
        validation_started = time.perf_counter()
        acc = classifier_accuracy(ema.model, data['val'], cfg, batches=val_loader)
        validation_seconds = time.perf_counter() - validation_started
        if acc > best_acc:
            best_acc = acc
            atomic_save(dict(model=cpu_state(ema.model), val_accuracy=acc,
                             protocol=CLASSIFIER_PROTOCOL_V5), best)
        schedule.step()
        atomic_save(dict(model=cpu_state(net), ema=cpu_state(ema.model), optimizer=opt.state_dict(),
                         scheduler=schedule.state_dict(), epoch=epoch, protocol=protocol,
                         epochs=protocol['epochs'], extra_epochs=protocol['extra_epochs'],
                         mixup=cfg.classifier_mixup, best_acc=best_acc, rng=rng_state(),
                         ema_reference_batch=reference_batch, fast_runtime=runtime), last)
        row = dict(epoch=epoch+1, loss=mean_loss, val_acc=acc, best_acc=best_acc,
                   train_seconds=train_seconds, validation_seconds=validation_seconds,
                   images_per_second=n/max(train_seconds, 1e-9), batch=settings['batch'],
                   precision=runtime['precision'], lr=used_lr)
        with (folder / 'throughput.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row) + '\n')
        print(f'classifier {epoch+1}/{total_budget} loss={mean_loss:.4f} val_acc={acc:.4f} '
              f'train_seconds={train_seconds:.2f} images/s={row["images_per_second"]:.1f} '
              f'lr={used_lr:.6g} Checkpoint saved: {last}', flush=True)
        if STOP_REQUESTED:
            raise KeyboardInterrupt('Stopped after saving a completed V5 classifier epoch')
    net.load_state_dict(safe_load(best)['model'])
    net.eval()
    report = select_classifier_bn_v5(net, data, cfg, folder)
    final_acc = report['selected_val_accuracy']
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    print('Classifier validation accuracy:', final_acc, '; clean-data gate:', cfg.classifier_clean_gate, flush=True)
    if cfg.profile == 'research' and final_acc < cfg.classifier_clean_gate:
        print('CLASSIFIER_GATE_FAIL: reconstructed .79 accuracy is not established; '
              'strict paper-target controller may report seed infeasible.', flush=True)
    return net


def import_classifier(data, cfg):
    """V5 fresh-root policy: old checkpoints require an explicit root CLI option.

    select_evaluator resolves this global dynamically. This deliberately bypasses
    the inherited V3 implicit legacy-root import while retaining exact V5 resume.
    """
    print('V5 classifier: train fresh or resume this V5 run; no implicit legacy import.', flush=True)
    return train_classifier(data, cfg)


"""V5 namespace extension: execute after the V4/server definitions.

The transmitter remains prefix slimmable and sends exactly 32*c complex
symbols.  Receiver capacity is independent of c by default.  This is an
explicit architectural extension, rather than the architecture in the paper.
"""


@dataclass
class V5Config(V4Config):
    implementation_version: str = '5.0-asymmetric-receiver-safe-expansion'
    shared_channels: int = 64
    max_width: int = 384
    minimum_width_fraction: float = .5
    encoder_blocks: int = 4
    decoder_width: int = 384
    decoder_policy: str = 'fixed'
    decoder_minimum_fraction: float = .5
    decoder_blocks: tuple = (6, 4, 2)
    receiver_attention: bool = True
    transceiver_channels_last: bool = True
    warmup_epochs: int = 60
    pilot_epochs: int = 8
    joint_epochs: int = 800
    tune_epochs: int = 50
    progressive_updates: int = 2000
    distillation_weight: float = .2
    distillation_teacher_snr_bonus: float = 0.
    semantic_images: int = 16
    snr_min_db: float = 0.
    snr_max_db: float = 20.
    scope: str = ('asymmetric receiver extension; prefix-slimmable encoder and payload; '
                  'validation-selected training; no exact paper reproduction claim')


def configure_v5(cfg, budget='full'):
    cfg = configure_v4(cfg, budget)
    if cfg.profile == 'debug':
        cfg.shared_channels = 8
        cfg.decoder_width = 16
        cfg.encoder_blocks = 1
        cfg.decoder_blocks = (1, 1, 1)
        cfg.progressive_updates = 1
        cfg.semantic_images = 2
        cfg.transceiver_channels_last = False
        cfg.distillation_teacher_snr_bonus = 0.
    elif budget == 'quick':
        cfg.warmup_epochs = 10
        cfg.pilot_epochs = 3
        cfg.joint_epochs = 160
        cfg.tune_epochs = 20
        cfg.progressive_updates = 800
    else:
        # configure_v4 changes only debug/quick epoch budgets; full V5 defaults survive.
        pass
    assert cfg.decoder_policy in ('fixed', 'slimmable')
    assert 0 < cfg.decoder_minimum_fraction <= 1
    assert 0 < cfg.minimum_width_fraction <= 1
    assert cfg.max_width >= 8 and cfg.decoder_width >= 8
    assert cfg.max_width % 8 == 0 and cfg.decoder_width % 8 == 0
    assert cfg.encoder_blocks >= 1 and len(cfg.decoder_blocks) == 3
    assert min(cfg.decoder_blocks) >= 1 and cfg.progressive_updates >= 0
    assert cfg.distillation_weight >= 0 and cfg.semantic_images >= 1
    assert cfg.snr_max_db > cfg.snr_min_db
    return cfg


def _v5_round_width(value, maximum):
    return max(8, min(int(maximum), int(math.ceil(float(value) / 8.)) * 8))


def _v5_decoder_stage_width(value, maximum):
    # At research widths divisible by 64, eight attention heads retain a head
    # dimension divisible by eight (384 -> 384/256/128; 512 -> 512/384/192).
    # Small CPU-debug configurations continue to use eight-channel granularity.
    quantum = 64 if maximum >= 64 and maximum % 64 == 0 else 8
    return max(8, min(int(maximum), int(math.ceil(float(value) / quantum)) * quantum))


class PrefixRMSNorm(nn.Module):
    """Per-location RMS normalization with FP32 statistics and native dtype output."""
    def __init__(self, maximum, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(maximum))
        self.bias = nn.Parameter(torch.zeros(maximum))
        self.eps = eps

    def forward(self, x):
        channels = x.shape[1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            v = x.float()
            y = v * torch.rsqrt(v.square().mean(1, keepdim=True) + self.eps)
            y = y * self.weight[:channels][None, :, None, None]
            y = y + self.bias[:channels][None, :, None, None]
        return y.to(x.dtype)


class V5Condition(nn.Module):
    """Rate/SNR modulation. Receiver uses estimated SNR from received pilots only."""
    def __init__(self, maximum):
        super().__init__()
        self.maximum = maximum
        self.fc1 = nn.Linear(3, 64)
        self.fc2 = nn.Linear(64, 2 * maximum)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, snr, c):
        s = snr_vector(snr, len(x), x.device)
        rate = torch.full_like(s, float(c) / 48.)
        condition = torch.stack([s / 20., rate, torch.log2(rate.clamp_min(1e-5)) / 3.], 1)
        affine = self.fc2(F.silu(self.fc1(condition)))
        width = x.shape[1]
        gain = 1. + .25 * torch.tanh(affine[:, :width])
        bias = .1 * torch.tanh(affine[:, self.maximum:self.maximum + width])
        return x * gain.to(x.dtype)[:, :, None, None] + bias.to(x.dtype)[:, :, None, None]


class V5Residual(nn.Module):
    """Pre-normalized residual block; zero output branch makes depth initially stable."""
    def __init__(self, maximum):
        super().__init__()
        self.norm1 = PrefixRMSNorm(maximum)
        self.norm2 = PrefixRMSNorm(maximum)
        self.conv1 = SlimConv(maximum, maximum, kernel=3)
        self.conv2 = SlimConv(maximum, maximum, kernel=3)
        self.condition = V5Condition(maximum)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, width, snr, c):
        y = self.conv1(F.silu(self.norm1(x)), width)
        y = self.condition(self.norm2(y), snr, c)
        return x + self.conv2(F.silu(y), width)


class V5SpatialAttention(nn.Module):
    """Attention runs only at 8x8 or 16x16, with separately sliced Q/K/V weights."""
    def __init__(self, maximum, heads=8):
        super().__init__()
        self.heads = heads
        self.norm = PrefixRMSNorm(maximum)
        self.q = SlimConv(maximum, maximum, kernel=1)
        self.k = SlimConv(maximum, maximum, kernel=1)
        self.v = SlimConv(maximum, maximum, kernel=1)
        self.projection = SlimConv(maximum, maximum, kernel=1)
        self.condition = V5Condition(maximum)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.last_attention_macs = 0

    def forward(self, x, width, snr, c):
        assert width % self.heads == 0
        b, _, h, w = x.shape
        assert h <= 16 and w <= 16, 'No quadratic attention at full image resolution.'
        y = self.condition(self.norm(x), snr, c)
        def project(conv):
            return conv(y, width).flatten(2).reshape(b, self.heads, width // self.heads, h*w).transpose(-2, -1)
        q, k, v = project(self.q), project(self.k), project(self.v)
        z = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False)
        z = z.transpose(-2, -1).reshape(b, width, h, w)
        self.last_attention_macs = 2 * b * (h*w) ** 2 * width
        return x + self.projection(z, width)


class AsymmetricSlimmableJSCC(nn.Module):
    """Variable-cost transmitter, variable-length codeword, capacity-preserving receiver.

    Nothing derived from the source image is passed around the physical channel.
    The only decoder inputs are received/equalized symbols, active rate and the
    nominal/estimated SNR.  Shared source features are transmitter-local caches.
    """
    def __init__(self, cfg):
        super().__init__()
        self.width_max = cfg.max_width
        self.minimum_width_fraction = cfg.minimum_width_fraction
        self.decoder_width_max = cfg.decoder_width
        self.decoder_policy = cfg.decoder_policy
        self.decoder_minimum_fraction = cfg.decoder_minimum_fraction
        self.decoder_stage_maxima = (
            cfg.decoder_width,
            _v5_decoder_stage_width(cfg.decoder_width * 2 / 3, cfg.decoder_width),
            _v5_decoder_stage_width(cfg.decoder_width / 3, cfg.decoder_width),
        )
        self.receiver = cfg.receiver
        self.pilot_symbols = cfg.pilot_symbols
        self.inference_micro = cfg.batch
        self.channels_last = bool(cfg.transceiver_channels_last)
        self.inference_precision = 'bf16' if cfg.amp else 'fp32'
        shared = cfg.shared_channels
        self.shared = SlimConv(3, shared, kernel=5, stride=2)
        self.shared_norm = PrefixRMSNorm(shared)
        self.encoder_down = SlimConv(shared, cfg.max_width, kernel=5, stride=2)
        self.encoder_condition = V5Condition(cfg.max_width)
        self.encoder_blocks = nn.ModuleList([V5Residual(cfg.max_width) for _ in range(cfg.encoder_blocks)])
        self.latent_head = SlimConv(cfg.max_width, 48, kernel=3)
        self.decoder_input = SlimConv(48, self.decoder_stage_maxima[0], kernel=3)
        self.decoder_conditions = nn.ModuleList([V5Condition(w) for w in self.decoder_stage_maxima])
        self.decoder_groups = nn.ModuleList([
            nn.ModuleList([V5Residual(w) for _ in range(depth)])
            for w, depth in zip(self.decoder_stage_maxima, cfg.decoder_blocks)
        ])
        self.decoder_up = nn.ModuleList([
            SlimConv(self.decoder_stage_maxima[i], self.decoder_stage_maxima[i+1], kernel=3)
            for i in range(2)
        ])
        self.attention_enabled = bool(cfg.receiver_attention)
        self.attention8 = nn.ModuleList([V5SpatialAttention(self.decoder_stage_maxima[0]) for _ in range(2)]) if self.attention_enabled else nn.ModuleList()
        self.attention16 = V5SpatialAttention(self.decoder_stage_maxima[1]) if self.attention_enabled else None
        self.output_norm = PrefixRMSNorm(self.decoder_stage_maxima[2])
        self.out = SlimConv(self.decoder_stage_maxima[2], 3, kernel=3)
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def width(self, c):
        assert int(c) == c and c in CS
        fraction = self.minimum_width_fraction + (1 - self.minimum_width_fraction) * c / 48.
        return _v5_round_width(self.width_max * fraction, self.width_max)

    def decoder_widths(self, c):
        assert int(c) == c and c in CS
        fraction = 1. if self.decoder_policy == 'fixed' else self.decoder_minimum_fraction + (1 - self.decoder_minimum_fraction) * c / 48.
        return tuple(_v5_round_width(w*fraction, w) for w in self.decoder_stage_maxima)

    def features(self, x, snr):
        assert x.ndim == 4 and x.shape[1:] == (3, 32, 32), 'Only 32x32 CIFAR images are supported.'
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return F.silu(self.shared_norm(self.shared(x, len(self.shared.bias))))

    def encode(self, q, c, snr):
        width = self.width(c)
        y = self.encoder_condition(self.encoder_down(q, width), snr, c)
        for block in self.encoder_blocks:
            y = block(y, width, snr, c)
        z = self.latent_head(F.silu(y), int(c))
        assert z.shape[1:] == (int(c), 8, 8)
        return power_normalize(z)

    def decode(self, z, c, snr):
        widths = self.decoder_widths(c)
        assert z.shape[1:] == (int(c), 8, 8)
        y = self.decoder_input(z, widths[0])
        for stage, (blocks, width, condition) in enumerate(zip(self.decoder_groups, widths, self.decoder_conditions)):
            if stage:
                # Interpolation is spatial only. It neither adds channel symbols nor source information.
                y = F.interpolate(y, scale_factor=2., mode='bilinear', align_corners=False)
                y = self.decoder_up[stage-1](y, width)
            y = condition(y, snr, c)
            for index, block in enumerate(blocks):
                y = block(y, width, snr, c)
                if stage == 0 and self.attention_enabled:
                    if index == len(blocks)//2 - 1:
                        y = self.attention8[0](y, width, snr, c)
                    if index == len(blocks)-1:
                        y = self.attention8[1](y, width, snr, c)
            if stage == 1 and self.attention16 is not None:
                y = self.attention16(y, width, snr, c)
        return torch.sigmoid(self.out(F.silu(self.output_norm(y)), 3)).float()

    def _receive_and_decode(self, q, c, snr, channel, noise=None, h=None, pilot_noise=None):
        z = self.encode(q, c, snr)
        if self.receiver == 'pilot_mmse':
            z, receiver_snr, _ = receive_with_pilots(z, snr, channel, self.pilot_symbols, noise, h, pilot_noise)
        else:
            z = wireless_channel(z, snr, channel, noise, h)
            receiver_snr = snr
        return self.decode(z, c, receiver_snr)

    def from_features(self, q, c, snr, channel, noise=None, h=None, pilot_noise=None):
        if self.training or len(q) <= self.inference_micro:
            return self._receive_and_decode(q, c, snr, channel, noise, h, pilot_noise)
        # Draw one batch of channel observations, then slice; changing micro batch
        # cannot silently change fading/noise and invalidate controller comparisons.
        s = snr_vector(snr, len(q), q.device)
        if noise is None:
            noise = torch.randn(len(q), 32*int(c), 2, device=q.device)
        if h is None:
            h = torch.randn(len(q), 1, 2, device=q.device) / math.sqrt(2.)
        if pilot_noise is None:
            pilot_noise = torch.randn(len(q), self.pilot_symbols, 2, device=q.device)
        result = []
        for start in range(0, len(q), self.inference_micro):
            end = start + self.inference_micro
            result.append(self._receive_and_decode(q[start:end], c, s[start:end], channel,
                noise[start:end], h[start:end], pilot_noise[start:end]))
        return torch.cat(result)

    def forward(self, x, c, snr, channel='awgn', noise=None, h=None, pilot_noise=None):
        return self.from_features(self.features(x, snr), int(c), snr, channel, noise, h, pilot_noise)


# Preserve every existing evaluator/controller call site.
PerformanceJSCC = AsymmetricSlimmableJSCC


def performance_spec(cfg):
    # Physical GPU microbatch is a runtime setting, not a change to the objective.
    keys = ['implementation_version', 'profile', 'seed', 'max_width', 'shared_channels',
            'minimum_width_fraction', 'encoder_blocks', 'decoder_width', 'decoder_policy',
            'decoder_minimum_fraction', 'decoder_blocks', 'receiver_attention', 'receiver',
            'pilot_symbols', 'warmup_epochs', 'pilot_epochs', 'joint_epochs', 'tune_epochs',
            'effective_batch', 'val_images', 'val_repeats', 'eval_every', 'tta_search', 'amp',
            'controller_cs', 'transceiver_channels_last', 'progressive_updates',
            'distillation_weight', 'distillation_teacher_snr_bonus', 'semantic_images',
            'snr_min_db', 'snr_max_db']
    # Settings are also written as JSON by the server. Canonical sequence types
    # prevent a valid restart from failing a tuple-versus-list comparison.
    return {k: list(getattr(cfg, k)) if isinstance(getattr(cfg, k), tuple) else getattr(cfg, k) for k in keys}


def warm_start_performance(model, cfg):
    # Old symmetric receiver tensors must never be silently reused in a new architecture.
    return dict(source=None, exact=0, expanded=0, exact_resume=False,
                reason='V5 asymmetric architecture starts fresh; only V5 exact-spec stage checkpoints resume.')


def v5_training_rates(cfg, stage, step, rate_weights):
    if stage['kind'] == 'warmup':
        return [48]
    progress = min(1., step / max(1, cfg.progressive_updates))
    # Full-width warmup is followed by a smooth increase in compression difficulty.
    floor = 24 if progress < .2 else (16 if progress < .4 else (12 if progress < .6 else (8 if progress < .8 else 6)))
    # LR/loss pilot trials must see all target rates to make their validation
    # comparison informative. The long joint stage retains its own curriculum.
    if stage['kind'] == 'semantic' or stage.get('name', '').startswith('pilot_') or cfg.progressive_updates == 0:
        floor = 6
    pool = sorted(set(c for c in cfg.controller_cs if c >= floor) | {floor, 48})
    benchmark = [c for c in BENCH_CS if c >= floor]
    rotating = benchmark[step % len(benchmark)] if benchmark else floor
    weighted = [c for c in BENCH_CS if c >= floor]
    if weighted:
        probabilities = [rate_weights[BENCH_CS.index(c)] for c in weighted]
        sampled = random.choices(weighted, probabilities, k=1)[0]
    else:
        sampled = random.choice(pool)
    return list(dict.fromkeys([48, floor, rotating, sampled, random.choice(pool)]))


def update_performance(model, ema, opt, scaler, x, y, cfg, classifier, stage, step, rate_weights):
    model.train()
    ema.model.eval()
    opt.zero_grad(set_to_none=True)
    choices = v5_training_rates(cfg, stage, step, rate_weights)
    n = len(x)
    cut = max(1, n//2)
    total = torch.zeros((), device=DEVICE)
    amp = bool(cfg.amp and DEVICE.type == 'cuda')
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    for channel, start, end in [('awgn', 0, cut), ('rayleigh', cut, n)]:
        count = end-start
        if not count:
            continue
        snrs = ((torch.arange(count) + torch.rand(count)) *
                (cfg.snr_max_db-cfg.snr_min_db)/count + cfg.snr_min_db)[torch.randperm(count)]
        for lo in range(start, end, cfg.batch):
            hi = min(end, lo+cfg.batch)
            xi = x[lo:hi].to(DEVICE, non_blocking=True)
            yi = y[lo:hi].to(DEVICE, non_blocking=True)
            s = snrs[lo-start:hi-start].to(DEVICE, non_blocking=True)
            flips = torch.rand(len(xi), device=DEVICE) < .5
            xi = torch.where(flips[:, None, None, None], xi.flip(-1), xi)
            if model.channels_last:
                xi = xi.contiguous(memory_format=torch.channels_last)
            # Paired channels for the full-rate teacher and every student. Only
            # training uses source images in teacher/student reconstruction losses.
            noise = torch.randn(len(xi), 32*48, 2, device=DEVICE)
            h = torch.randn(len(xi), 1, 2, device=DEVICE) / math.sqrt(2.)
            pilot_noise = torch.randn(len(xi), cfg.pilot_symbols, 2, device=DEVICE)
            teacher = None
            if cfg.distillation_weight > 0 and stage['kind'] != 'warmup':
                with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=dtype, enabled=amp):
                    teacher = ema.model(xi, 48, s + cfg.distillation_teacher_snr_bonus, channel,
                                        noise, h, pilot_noise).detach().float()
            clean_logits = clean_features = None
            semantic_count = min(cfg.semantic_images, len(xi))
            if stage['semantic'] > 0 or stage['feature'] > 0:
                with torch.no_grad():
                    clean_logits, clean_features = classifier_semantics(classifier, xi[:semantic_count])
            for c in choices:
                with torch.autocast(device_type=DEVICE.type, dtype=dtype, enabled=amp):
                    rec = model(xi, c, s, channel, noise[:, :32*c], h, pilot_noise)
                    errors = mse_each(rec, xi)
                    loss = reconstruction_loss(errors, stage['blend'])
                    if teacher is not None and c < 48:
                        # A weak early teacher is ignored per image. The training-only
                        # oracle gate never enters receiver inference or Safe BO.
                        teacher_error = mse_each(teacher, xi)
                        mask = (teacher_error < errors.detach()).float()
                        distillation = (mse_each(rec, teacher) * mask).mean()
                        loss = loss + cfg.distillation_weight * distillation
                    if clean_logits is not None:
                        logits, features = classifier_semantics(classifier, rec[:semantic_count].float())
                        sem = .5*F.cross_entropy(logits, yi[:semantic_count]) + .5*F.kl_div(
                            F.log_softmax(logits/2., 1), F.softmax(clean_logits/2., 1), reduction='batchmean')*4.
                        feat = (features-clean_features).square().sum(1).mean()
                        loss = loss + stage['semantic']*sem + stage['feature']*feat
                    loss = loss * (len(xi)/n) / len(choices)
                scaler.scale(loss).backward()
                total = total + loss.detach()
    scaler.unscale_(opt)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
    if scaler.is_enabled():
        finite = bool(torch.isfinite(grad).item())
        if finite:
            scaler.step(opt)
            scaler.update()
            ema.update(model)
        else:
            scaler.update(new_scale=max(1., scaler.get_scale()/2))
        stepped = finite
    else:
        # error_if_nonfinite above already verifies the norm once per optimizer update.
        opt.step()
        ema.update(model)
        stepped = True
    value = float(total.item())
    if not math.isfinite(value):
        raise FloatingPointError('Non-finite V5 training loss')
    return value, stepped


def active_flops(model, c, device=DEVICE):
    """Executed convolution plus attention-matmul FLOPs, not a total-instruction count."""
    macs = [0]
    hooks = []
    def count(module, args, output):
        x = args[0]
        k = module.weight.shape[-1]
        if module.transpose:
            macs[0] += x.shape[0]*x.shape[2]*x.shape[3]*x.shape[1]*output.shape[1]*k*k
        else:
            macs[0] += output.shape[0]*output.shape[2]*output.shape[3]*output.shape[1]*x.shape[1]*k*k
    for module in model.modules():
        if isinstance(module, SlimConv):
            hooks.append(module.register_forward_hook(count))
    prior = model.training
    try:
        model.eval()
        with torch.inference_mode():
            model(torch.zeros(1, 3, 32, 32, device=device), c, 15., 'awgn')
        attention = sum(m.last_attention_macs for m in model.modules() if isinstance(m, V5SpatialAttention))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(prior)
    return int(2*(macs[0]+attention))


if '_V5_OLD_TRAIN_PERFORMANCE' not in globals():
    _V5_OLD_TRAIN_PERFORMANCE = train_performance


def train_performance(data, classifier, cfg):
    # The V4 orchestrator resolves its globals dynamically: it now uses this
    # architecture, signature, objective, teacher and fresh initialization policy.
    return _V5_OLD_TRAIN_PERFORMANCE(data, classifier, cfg)


"""V5 server integration; appended after the original core and V5 model definitions."""
from v5_safe_bo import (SafeBOConfig,SafeBOEpisode,freeze_diagnostic_thresholds,
                        aggregate_measurements,validate_measurement)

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


_v5_resolve_paths=resolve_server_paths
def resolve_server_paths(args):
    # CPU debug and research must never collide, even if the user runs both in one folder.
    if args.run_name is None:
        args=copy.copy(args)
        tag=re.sub(r'[^A-Za-z0-9_-]','_',str(args.gpu))
        args.run_name=f'v5_{args.profile}_{args.decoder_policy}_h200_gpu{tag}'
    return _v5_resolve_paths(args)


def server_config(args):
    paths=resolve_server_paths(args)
    cfg=V5Config(profile=args.profile,root=str(paths['root']),legacy_root=str(paths['legacy']),
        cifar100_path=str(args.data.expanduser()),cifar_cache_root=str(paths['cache']),
        receiver=args.receiver,batch=args.micro_batch,controller_batch=args.controller_batch,
        controller_runs=args.controller_runs,controller_rounds=args.controller_rounds,
        tta_search=not args.no_tta,link_context=not args.no_pilot_context,
        known_channel_context=False,full_table_ii=not args.preview_table,
        final_test_images=args.test_images,test_repeats=args.test_repeats,workers=args.workers,
        max_width=args.encoder_width,minimum_width_fraction=args.encoder_floor,
        decoder_width=args.decoder_width,decoder_policy=args.decoder_policy,
        decoder_minimum_fraction=args.decoder_floor,receiver_attention=not args.no_receiver_attention,
        effective_batch=args.effective_batch,distillation_weight=args.distillation_weight,
        val_images=args.validation_images)
    cfg=install_fast_runtime(args,configure_v5(cfg,args.budget))
    if cfg.profile=='research' and args.micro_batch==0:
        cfg.batch=128 if torch.cuda.get_device_properties(0).total_memory/2**30>=100 else cfg.batch
    if cfg.profile=='research':
        if args.warmup_epochs is not None:cfg.warmup_epochs=args.warmup_epochs
        if args.joint_epochs is not None:cfg.joint_epochs=args.joint_epochs
    cfg.classifier_warmup_epochs=args.classifier_warmup_epochs if cfg.profile=='research' else 0
    cfg.classifier_bn_batches=args.classifier_bn_batches if cfg.profile=='research' else 2
    cfg.cache_transceiver_gpu=bool(args.cache_transceiver_gpu and cfg.profile=='research' and DEVICE.type=='cuda')
    if cfg.effective_batch<2 or cfg.warmup_epochs<1 or cfg.joint_epochs<1:
        raise ValueError('Positive training budgets and effective batch >=2 are required.')
    if not 0<=args.min_clean_accuracy<=1 or not 0<args.bo_accuracy<1:
        raise ValueError('Accuracy must be a fraction.')
    if args.bo_beta<1.96 or args.bo_length_scale<=0 or args.bo_seed_repeats<2 or args.bo_calibration_repeats<1:
        raise ValueError('Invalid Safe BO uncertainty/calibration settings.')
    if args.symbol_rate<=0 or args.latency_repeats<2 or args.latency_warmups<0 or not 6<args.bo_diagnostic_target<48 or args.bo_timing_guard<0:
        raise ValueError('Invalid physical-rate/latency measurement settings.')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',args.bo_tag) or '..' in args.bo_tag:
        raise ValueError('--bo-tag must be a single name, not a path.')
    return cfg,paths


@contextmanager
def v5_amp(cfg):
    with torch.autocast(device_type=DEVICE.type,dtype=torch.bfloat16,
                        enabled=DEVICE.type=='cuda' and cfg.amp):
        yield


def v5_inference(model,x,c,snr,channel,cfg,seed):
    with torch.inference_mode(),v5_amp(cfg):
        noise,h,pn=radio_draws(len(x),c,DEVICE,seed,model.pilot_symbols)
        return model(x,c,snr,channel,noise,h,pn).float()


_v5_epoch_loader_cpu=epoch_loader
def make_v5_training_cache(ds,device):
    """Cache raw uint8 train images only; augmentation remains in the saved-RNG training step."""
    if not isinstance(ds,ImageSubset) or not hasattr(ds.base,'data') or not hasattr(ds.base,'targets'):
        raise TypeError('GPU cache requires canonical ImageSubset CIFAR data.')
    indices=np.asarray(ds.indices,dtype=np.int64)
    raw=np.asarray(ds.base.data)[indices]
    if raw.dtype!=np.uint8 or raw.shape[1:]!=(32,32,3):raise ValueError('Expected CIFAR uint8 NHWC images.')
    x=torch.from_numpy(raw).permute(0,3,1,2).contiguous().to(device)
    y=torch.as_tensor(np.asarray(ds.base.targets)[indices],dtype=torch.long,device=device)
    return x,y


def epoch_loader(ds,cfg,epoch,cursor):
    if not getattr(cfg,'cache_transceiver_gpu',False) or not isinstance(ds,ImageSubset):
        return _v5_epoch_loader_cpu(ds,cfg,epoch,cursor)
    signature=(id(ds.base),tuple(ds.indices))
    existing=getattr(cfg,'_v5_training_cache',None)
    if existing is None or existing['signature']!=signature:
        x,y=make_v5_training_cache(ds,DEVICE)
        cfg._v5_training_cache=dict(signature=signature,x=x,y=y)
        print('Cached transceiver TRAIN uint8 images on GPU:',len(ds),
              'MiB',round((x.numel()*x.element_size()+y.numel()*y.element_size())/2**20,1),flush=True)
    cache=cfg._v5_training_cache
    order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(cfg.seed+epoch*1009)).tolist()
    def batches():
        for start in range(cursor,len(order),cfg.effective_batch):
            index=torch.as_tensor(order[start:start+cfg.effective_batch],device=DEVICE,dtype=torch.long)
            yield cache['x'].index_select(0,index).float().div_(255.),cache['y'].index_select(0,index)
    return batches()


@torch.inference_mode()
def evaluate_grid(model,classifier,ds,cfg,channel,repeats=1,limit=None,cs=None,snrs=None):
    model.eval();classifier.eval() if classifier is not None else None
    ds=Subset(ds,range(min(limit,len(ds)))) if limit else ds
    rows=[];cs=cs or BENCH_CS;snrs=snrs or SNRS
    batches=loader(ds,cfg,batch=cfg.batch)
    for c in cs:
        for snr in snrs:
            all_p=[];all_a=[];repeat_p=[];repeat_a=[];total_mse=0.;n=0
            for repeat in range(repeats):
                pp=[];aa=[]
                for batch,(x,y) in enumerate(batches):
                    x=x.to(DEVICE,non_blocking=True);y=y.to(DEVICE,non_blocking=True)
                    seed=cfg.seed+100000*repeat+1000*c+int(snr*10)+batch*17
                    rec=v5_inference(model,x,c,snr,channel,cfg,seed)
                    p=psnr_each(x,rec).cpu().tolist();pp.extend(p)
                    if classifier is not None:aa.extend((classifier(rec).argmax(1)==y).cpu().tolist())
                    total_mse+=mse_each(rec,x).sum().item();n+=len(x)
                repeat_p.append(float(np.mean(pp)));all_p.extend(pp)
                if aa:repeat_a.append(float(np.mean(aa)));all_a.extend(aa)
            row=dict(channel=channel,c=int(c),ratio=c/96.,transmitted_ratio=transmitted_ratio(model,c),
                     snr_db=float(snr),mean_image_psnr_db=float(np.mean(all_p)),
                     pooled_mse_psnr_db=-10*math.log10(max(total_mse/max(n,1),1e-12)),
                     accuracy=float(np.mean(all_a)) if all_a else float('nan'),
                     psnr_channel_mc_se_db=float(np.std(repeat_p,ddof=1)/math.sqrt(repeats)) if repeats>1 else float('nan'),
                     accuracy_channel_mc_se=float(np.std(repeat_a,ddof=1)/math.sqrt(repeats)) if repeats>1 and repeat_a else float('nan'),
                     channel_draws=repeats,images=len(ds),profile=cfg.profile,
                     inference_precision='bf16' if DEVICE.type=='cuda' and cfg.amp else 'fp32')
            if c in BENCH_CS and float(snr) in SNRS:
                i=BENCH_CS.index(c);j=SNRS.index(float(snr))
                row.update(paper_psnr_db=PAPER_PSNR[channel][i][j],paper_accuracy=PAPER_ACC[channel][i][j])
                row.update(psnr_gap_db=row['mean_image_psnr_db']-row['paper_psnr_db'],
                           accuracy_gap=row['accuracy']-row['paper_accuracy'])
            rows.append(row)
    return pd.DataFrame(rows)


def preflight_v5(cfg):
    def trial():
        net=PerformanceJSCC(cfg).to(DEVICE)
        if cfg.transceiver_channels_last:net=net.to(memory_format=torch.channels_last)
        ema=EMA(net,.995);opt=torch.optim.AdamW(net.parameters(),lr=2e-4,foreach=True)
        scaler=torch.amp.GradScaler('cuda',enabled=False)
        n=min(cfg.effective_batch,max(2,2*cfg.batch))
        x=torch.rand(n,3,32,32);y=torch.zeros(n,dtype=torch.long)
        if DEVICE.type=='cuda':torch.cuda.reset_peak_memory_stats()
        loss,stepped=update_performance(net,ema,opt,scaler,x,y,cfg,None,
            make_stage('preflight','joint',1,2e-4),cfg.progressive_updates+1,[1.]*4)
        if not stepped or not math.isfinite(loss):raise FloatingPointError('V5 preflight update is not finite.')
        with torch.inference_mode():
            for c in (6,48):
                z=net.encode(net.features(x[:2].to(DEVICE),15.),c,15.)
                if tuple(z.shape)!=(2,c,8,8):raise RuntimeError('Wrong latent shape.')
                energy=z.float().flatten(1).square().sum(1)/(32*c)
                if not torch.allclose(energy,torch.ones_like(energy),atol=2e-4):raise RuntimeError('Power normalization failed.')
        return torch.cuda.max_memory_allocated()/torch.cuda.get_device_properties(0).total_memory if DEVICE.type=='cuda' else 0.
    while True:
        oom=False
        try:fraction=trial()
        except torch.cuda.OutOfMemoryError:oom=True;fraction=1.
        if DEVICE.type=='cuda':torch.cuda.empty_cache()
        if not oom and fraction<.80:break
        if cfg.batch<=2:raise RuntimeError('V5 preflight cannot fit the requested model. Reduce --decoder-width / --encoder-width.')
        cfg.batch=max(2,cfg.batch//2);print('V5 preflight reduces micro batch to',cfg.batch,flush=True)
    print('V5 preflight passed: micro batch',cfg.batch,'effective batch',cfg.effective_batch,flush=True)
    return dict(micro_batch=cfg.batch,effective_batch=cfg.effective_batch,peak_memory_fraction=fraction)


@torch.inference_mode()
def v5_latency_measurement(model,x,c,snr,channel,cfg,args,seed):
    """Batch-one feature+encoder+pilot receiver+decoder processing; radio simulation excluded."""
    model.eval();xi=x[:1].float();parts=[]
    repetitions=2 if cfg.profile=='debug' else args.latency_repeats
    warmups=0 if cfg.profile=='debug' else args.latency_warmups
    with v5_amp(cfg):
        for _ in range(warmups):model(xi,c,snr,channel)
        for repeat in range(repetitions):
            q,shared_ms=timed_call(lambda:model.features(xi,snr),DEVICE)
            z,encoder_ms=timed_call(lambda:model.encode(q,c,snr),DEVICE)
            noise,h,pn=radio_draws(1,c,DEVICE,seed+repeat,model.pilot_symbols)
            n0=10.**(-float(snr)/10.)
            physical=h if channel=='rayleigh' else torch.tensor([1.,0.],device=DEVICE).reshape(1,1,2)
            received=wireless_channel(z,snr,channel,noise,physical)
            pilot=physical+pn*math.sqrt(n0/2.)
            def receiver():
                if model.receiver=='paper_blind':return model.decode(received,c,snr)
                estimate=pilot.float().mean(1,keepdim=True)
                a,b=estimate[...,0],estimate[...,1]
                v=received.float().flatten(1).reshape(1,-1,2)
                den=(a.square()+b.square()+n0).clamp_min(1e-7)
                eq=torch.stack([(a*v[...,0]+b*v[...,1])/den,(a*v[...,1]-b*v[...,0])/den],-1)
                estimated=(snr+10*torch.log10(estimate.square().sum(-1).flatten().clamp_min(1e-5))).clamp(-15.,30.)
                return model.decode(eq.reshape_as(z),c,estimated)
            _,decoder_ms=timed_call(receiver,DEVICE)
            parts.append([shared_ms,encoder_ms,decoder_ms])
    values=np.asarray(parts,dtype=float);total=values.sum(1)
    payload=32*int(c);pilots=model.pilot_symbols if model.receiver=='pilot_mmse' else 0
    airtime=(payload+pilots)/args.symbol_rate*1000.
    return dict(processing_ms=float(total.mean()),processing_sem_ms=max(.01,float(total.std(ddof=1)/math.sqrt(len(total)))),
                shared_ms=float(values[:,0].mean()),encoder_ms=float(values[:,1].mean()),
                receiver_ms=float(values[:,2].mean()),processing_p95_ms=float(np.quantile(total,.95)),
                airtime_ms=airtime,end_to_end_ms=float(total.mean()+airtime),
                samples=len(total),symbol_rate_assumption=args.symbol_rate,payload_complex_symbols=payload,pilot_complex_symbols=pilots,
                precision='bf16' if DEVICE.type=='cuda' and cfg.amp else 'fp32',batch=1,
                physical_channel_simulation_timed=False,classifier_timed=False,controller_timed=False)


class V5Measurement:
    """Frozen cohort evaluator. Decoder receives neither source image nor true channel."""
    def __init__(self,model,classifier,ds,indices,cfg,args,channel,snr,split):
        self.model=model.eval();self.classifier=classifier.eval();self.cfg=cfg;self.args=args
        self.channel=str(channel);self.snr=float(snr);self.split=split;self.indices=list(map(int,indices))
        self.cohort=hashlib.sha256(json.dumps(dict(split=split,indices=self.indices,seed=cfg.seed),sort_keys=True).encode()).hexdigest()
        x,y=next(iter(loader(Subset(ds,self.indices),cfg,batch=len(self.indices))))
        self.x=x.to(DEVICE,non_blocking=True);self.y=y.to(DEVICE,non_blocking=True)
    def context(self):
        return dict(channel=self.channel,snr_db=self.snr,source_cohort=self.cohort,
                    split=self.split,latency_scope=self.args.bo_latency_scope,
                    model_digest=model_digest(self.model),classifier=evaluator_signature(self.classifier))
    @torch.inference_mode()
    def __call__(self,action,seed):
        c=int(action)
        if c not in CS or float(c)!=float(action):raise ValueError('Action is not an implemented latent prefix.')
        rec=v5_inference(self.model,self.x,c,self.snr,self.channel,self.cfg,int(seed))
        p=psnr_each(self.x,rec).float()
        correct=(self.classifier(rec).argmax(1)==self.y).float();n=len(self.x);acc=float(correct.mean())
        timing=v5_latency_measurement(self.model,self.x,c,self.snr,self.channel,self.cfg,self.args,int(seed)+789)
        latency=timing['processing_ms'] if self.args.bo_latency_scope=='transceiver_processing' else timing['end_to_end_ms']
        mean=[float(p.mean()),acc,latency]
        # Wilson width avoids a spuriously tiny binomial uncertainty at 0/100% accuracy.
        z=self.args.bo_beta;den=1+z*z/n
        center=(acc+z*z/(2*n))/den
        half=z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/den
        accuracy_sem=max((acc-max(0.,center-half))/z,(min(1.,center+half)-acc)/z,.003)
        sem=[max(.03,float(p.std(unbiased=True)/math.sqrt(n))),accuracy_sem,timing['processing_sem_ms']]
        return validate_measurement(dict(mean=mean,sem=sem,n=n,provenance=dict(split=self.split,source_cohort=self.cohort,
            channel=self.channel,snr_db=self.snr,latency_scope=self.args.bo_latency_scope,
            model='frozen_trained_transceiver',channel_seed=int(seed),real_images=self.cfg.profile=='research',
            profile=self.cfg.profile,timing=timing,payload_ratio=c/96.,transmitted_ratio=transmitted_ratio(self.model,c))))


def _v5_measurement_digest(cfg,args,model,classifier):
    return dict(model=model_digest(model),classifier=evaluator_signature(classifier),
        controller_batch=cfg.controller_batch,seed=cfg.seed,profile=cfg.profile,
        channels=args.bo_channels,snrs=args.bo_snrs,strict_thresholds=[args.bo_psnr,args.bo_accuracy,args.bo_delay_ms],
        target_action=args.bo_diagnostic_target,calibration_repeats=args.bo_calibration_repeats,
        latency_scope=args.bo_latency_scope,latency_repeats=args.latency_repeats,latency_warmups=args.latency_warmups,
        bo_beta=args.bo_beta,bo_length_scale=args.bo_length_scale,bo_timing_guard=args.bo_timing_guard,
        symbol_rate=args.symbol_rate,calibration_rule='v5_sparse_anchor_lcb_v2',
        dtype='bf16' if DEVICE.type=='cuda' and cfg.amp else 'fp32',
        hardware=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU')


def v5_calibration(model,classifier,data,cfg,args,channel,snr,folder):
    path=folder/'frozen_diagnostic.json';spec=_v5_measurement_digest(cfg,args,model,classifier)
    spec.update(channel=channel,snr_db=snr)
    if path.exists():
        state=json.loads(path.read_text(encoding='utf-8'))
        if state['spec']!=spec:raise RuntimeError('Calibration settings changed. Choose a new --bo-tag.')
        return state
    count=min(cfg.controller_batch,len(data['gp_fit']))
    ids=panel_indices(data['gp_fit'],count,cfg.seed+1500)
    measure=V5Measurement(model,classifier,data['gp_fit'],ids,cfg,args,channel,snr,'threshold_validation_gp_fit')
    anchors=sorted(set([6,args.bo_diagnostic_target,48]))
    if not 6<args.bo_diagnostic_target<48:raise ValueError('--bo-diagnostic-target must be between6and48.')
    records={}
    for action in anchors:
        records[action]=[measure(action,cfg.seed+120000+int(snr*100)+action*1000+i)
                         for i in range(1 if cfg.profile=='debug' else args.bo_calibration_repeats)]
    strict=(args.bo_psnr,args.bo_accuracy,args.bo_delay_ms)
    aggregate=[aggregate_measurements(records[action]) for action in anchors]
    means=np.asarray([v['mean'] for v in aggregate]);errors=np.asarray([v['sem'] for v in aggregate])
    # Freeze rough scale/constant-prior calibration, not response observations, on sparse validation anchors.
    # GP amplitude is a standard-deviation scale, rather than a full peak-to-peak range.
    scales=np.maximum([2.,.05,.05],.5*np.ptp(means,axis=0)+2*np.median(errors,axis=0))
    timing_guard=max(.25,args.bo_timing_guard*float(np.max(means[:,2]+args.bo_beta*errors[:,2])))
    calibration=freeze_diagnostic_thresholds(records,strict,target_action=args.bo_diagnostic_target,
        confidence_sigma=args.bo_beta,latency_slack_ms=timing_guard,provenance=dict(split='gp_fit',source_cohort=measure.cohort,
            channel=channel,snr_db=snr,frozen_before_episode=True,canonical_test_used=False,
            timing_guard_fraction=args.bo_timing_guard,timing_guard_ms=timing_guard,
            purpose='diagnostic feasibility/frontier; never paper threshold reproduction'))
    result=dict(spec=spec,records={str(k):v for k,v in records.items()},diagnostic=calibration,
                strict_thresholds=list(strict),offline_gp_response_prefill=False,
                gp_prior=dict(mean=np.median(means,axis=0).tolist(),output_scale=scales.tolist(),
                    length_scale=args.bo_length_scale,source='sparse validation anchors only',
                    fitted_on_test=False,response_observations_prefilled=0))
    write_json(result,path);return result


def v5_controller_studies(model,classifier,data,cfg,args):
    root=Path(cfg.root)/'safe_bo'/args.bo_tag;root.mkdir(parents=True,exist_ok=True)
    channels=[x.strip() for x in args.bo_channels.split(',') if x.strip()]
    snrs=[float(x) for x in args.bo_snrs.split(',') if x.strip()]
    if not channels or not snrs or any(x not in CHANNELS for x in channels):raise ValueError('Invalid BO contexts.')
    if cfg.profile=='debug':channels=['awgn'];snrs=[15.]
    modes=['paper','diagnostic'] if args.bo_study=='both' else [args.bo_study]
    summaries=[]
    for channel in channels:
        for snr in snrs:
            context_root=root/f'{channel}_snr{snr:g}';context_root.mkdir(parents=True,exist_ok=True)
            calibration=v5_calibration(model,classifier,data,cfg,args,channel,snr,context_root)
            for run in range(cfg.controller_runs):
                n=min(cfg.controller_batch,len(data['gp_cal']))
                ids=panel_indices(data['gp_cal'],n,cfg.seed+4000+run*101)
                evaluator=V5Measurement(model,classifier,data['gp_cal'],ids,cfg,args,channel,snr,'controller_validation_gp_cal')
                for mode in modes:
                    thresholds=calibration['strict_thresholds'] if mode=='paper' else calibration['diagnostic']['thresholds']
                    provenance=dict(frozen_before_episode=True,study=mode,calibration_file=str(context_root/'frozen_diagnostic.json'),
                                    canonical_test_used=False,scope='empirical fixed-cohort mean QoS')
                    seed_action=45 if mode=='paper' else 48
                    domain=tuple(range(6,49))
                    bo=SafeBOConfig(actions=domain,thresholds=tuple(thresholds),seed_actions=(seed_action,),
                        confidence_sigma=args.bo_beta,length_scale=args.bo_length_scale,
                        seed_repeats=2 if cfg.profile=='debug' else args.bo_seed_repeats,
                        threshold_provenance=provenance,latency_scope=args.bo_latency_scope,
                        output_scale=tuple(calibration['gp_prior']['output_scale']),
                        prior_mean=tuple(calibration['gp_prior']['mean']),prior_provenance=calibration['gp_prior'],
                        latency_cost_weight=0.,seed_confidence_sigma=max(3.2,args.bo_beta),
                        include_controller_latency=False,seed=cfg.seed+run*101+int(snr*10))
                    episode_root=context_root/mode/f'run_{run:03d}'
                    episode=SafeBOEpisode(bo,evaluator.context(),evaluator,episode_root)
                    if STOP_REQUESTED:raise KeyboardInterrupt('Stop requested before Safe BO episode.')
                    episode.run(cfg.controller_rounds,validation_evaluator=evaluator,stop_callback=lambda:STOP_REQUESTED)
                    if STOP_REQUESTED:raise KeyboardInterrupt('Safe BO state saved between actual measurements.')
                    episode.render(animate=not args.no_animation,max_frames=30 if cfg.profile=='debug' else 50)
                    summary=episode.summary();summary.update(channel=channel,snr_db=snr,run=run,study=mode,
                        threshold_psnr=thresholds[0],threshold_accuracy=thresholds[1],threshold_latency=thresholds[2],
                        latency_scope=args.bo_latency_scope,canonical_test_used_for_selection=False,
                        directory=str(episode_root),profile=cfg.profile,exact_paper_reproduction=False)
                    action=summary.get('recommended_action')
                    if action is not None and summary.get('status') in ('round_budget_reached','posterior_converged_no_expander'):
                        test_n=min(cfg.controller_batch,len(data['test']))
                        test_ids=panel_indices(data['test'],test_n,cfg.seed+23000+run*17)
                        audit=V5Measurement(model,classifier,data['test'],test_ids,cfg,args,channel,snr,'canonical_test_post_episode_audit')
                        measured=audit(action,cfg.seed+24000+run*17)
                        summary.update(test_audit_psnr=measured['mean'][0],test_audit_accuracy=measured['mean'][1],
                                       test_audit_latency_ms=measured['mean'][2],
                                       test_audit_feasible=bool(measured['mean'][0]>=thresholds[0] and measured['mean'][1]>=thresholds[1] and measured['mean'][2]<=thresholds[2]))
                        write_json(measured,episode_root/'heldout_test_audit.json')
                    summaries.append(summary)
                    pd.json_normalize(summaries).to_csv(root/'study_summary.csv',index=False)
                    print('SAFE_BO_STUDY',json.dumps(summary),flush=True)
    return summaries


def v5_import_evaluator(data,cfg,args):
    if args.classifier_checkpoint:
        incoming=safe_load(args.classifier_checkpoint)
        net=Classifier(cfg.profile=='debug').to(DEVICE)
        state=incoming['model'] if isinstance(incoming,dict) and 'model' in incoming else incoming
        net.load_state_dict(state,strict=True);net.eval()
        for p in net.parameters():p.requires_grad_(False)
        clean=classifier_accuracy(net,data['val'],cfg)
        classifier=EvaluationClassifier(net,'identity',cfg.batch).to(DEVICE).eval()
        write_json(dict(source=str(args.classifier_checkpoint.resolve()),weights=model_digest(net),
                        validation_accuracy=clean,split='val',frozen=True),Path(cfg.root)/'classifier_import.json')
    else:classifier,clean=select_evaluator(data,cfg)
    if cfg.profile=='research' and clean<args.min_clean_accuracy:
        raise RuntimeError(f'Clean validation accuracy {clean:.4f} is below --min-clean-accuracy {args.min_clean_accuracy}. Improve the classifier first.')
    if cfg.profile=='research' and clean<.84:
        print('Classifier clean accuracy is below the 0.84 target; strict reconstructed-accuracy feasibility is not established.',flush=True)
    return classifier,float(clean)


def v5_final_evaluation(model,classifier,data,cfg,args):
    folder=Path(cfg.root)/'evaluation';folder.mkdir(parents=True,exist_ok=True)
    cs=BENCH_CS if cfg.full_table_ii else (12,24,48)
    snrs=SNRS
    if cfg.profile=='debug':cs=(12,48);snrs=(15.,)
    frames=[evaluate_grid(model,classifier,data['test'],cfg,ch,cfg.test_repeats,cfg.final_test_images,cs,snrs) for ch in CHANNELS]
    frame=pd.concat(frames,ignore_index=True);frame.to_csv(folder/'heldout_test_grid.csv',index=False)
    # Training and controller decisions have already finished; these measurements never change thresholds/model choice.
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for channel in CHANNELS:
        for c,group in frame[frame.channel==channel].groupby('c'):
            axes[0].plot(group.snr_db,group.mean_image_psnr_db,marker='o',label=f'{channel} c={c}')
            axes[1].plot(group.snr_db,group.accuracy,marker='o',label=f'{channel} c={c}')
    axes[0].set_ylabel('Mean-image PSNR (dB)');axes[1].set_ylabel('Top-1 accuracy')
    for ax in axes:ax.set_xlabel('Nominal SNR (dB)');ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(folder/'heldout_test_grid.png',dpi=150);plt.close(fig)
    paper=frame[frame.c.isin(BENCH_CS)]
    available='psnr_gap_db' in paper and len(paper)>0
    full_protocol=bool(cfg.profile=='research' and cfg.full_table_ii and len(paper)==40 and
                       min(cfg.final_test_images,len(data['test']))==10000 and cfg.test_repeats>=3)
    measured_met=bool(available and (paper.psnr_gap_db>=-.3).all() and (paper.accuracy_gap>=-.01).all())
    result=dict(profile=cfg.profile,images=min(cfg.final_test_images,len(data['test'])),channel_repeats=cfg.test_repeats,
                model_selection_split='val',canonical_test_used_for_training_or_thresholds=False,
                measured_subset_targets_met=measured_met,full_comparison_protocol=full_protocol,
                paper_quality_targets_met=bool(full_protocol and measured_met),
                exact_paper_reproduction=False,architecture=f'asymmetric receiver extension; decoder_policy={cfg.decoder_policy}',
                hardware=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU synthetic debug',
                precision='bf16' if DEVICE.type=='cuda' and cfg.amp else 'fp32')
    write_json(result,folder/'evaluation_summary.json');return result


def v5_model_report(model,data,cfg,args):
    folder=Path(cfg.root)/'architecture';folder.mkdir(parents=True,exist_ok=True)
    policy=model.decoder_policy;rows=[]
    # Counterfactual compute only: this does not pretend a sliced decoder was separately trained.
    try:
        for candidate_policy in ('fixed','slimmable'):
            model.decoder_policy=candidate_policy
            for c in (6,12,24,48):
                rows.append(dict(policy=candidate_policy,c=c,payload_ratio=c/96.,
                    encoder_channels=model.width(c),decoder_channels=list(model.decoder_widths(c)),
                    conv_attention_flops=active_flops(model,c),
                    quality_ablation=False,trained_policy=policy))
    finally:model.decoder_policy=policy
    pd.DataFrame(rows).to_csv(folder/'compute_policy_comparison.csv',index=False)
    receiver_prefixes=('decoder_','attention','output_norm','out.')
    report=dict(version=cfg.implementation_version,trained_decoder_policy=policy,
        parameters=sum(p.numel() for p in model.parameters()),
        receiver_parameters=sum(p.numel() for k,p in model.named_parameters() if k.startswith(receiver_prefixes)),
        cfg=performance_spec(cfg),payload_complex_symbols='32*c',pilot_complex_symbols=model.pilot_symbols if model.receiver=='pilot_mmse' else 0,
        full_decoder_capacity_at_small_rate=policy=='fixed',
        flops_scope='executed convolutions + attention matrix multiplies; excludes norm,FiLM,elementwise,interpolation',
        compute_only_ablation=True,no_quality_causality_claim=True)
    write_json(report,folder/'model_card.json')
    return report


def run_server(args,selection):
    info=verify_torch_device(args,selection);cfg,paths=server_config(args)
    root=paths['root'];root.mkdir(parents=True,exist_ok=True)
    with server_run_lock(root),server_log(root):
        write_json(info,root/('server_environment_'+time.strftime('%Y%m%d_%H%M%S')+'.json'))
        write_json({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},root/'server_arguments.json')
        spec=performance_spec(cfg);spec_path=root/'training_settings.json'
        if spec_path.exists() and json.loads(spec_path.read_text(encoding='utf-8'))!=spec:
            raise RuntimeError('V5 training settings differ from this run. Use a new --run-name; original files are preserved.')
        write_json(spec,spec_path);write_json(asdict(cfg),root/'config.json')
        print('V5 project:',paths['project'],'\nDataset:',args.data,'\nResults:',root,flush=True)
        print('Architecture:',cfg.decoder_policy,'receiver; slimmable encoder; latent c=6..48.',flush=True)
        seed_all(cfg.seed)
        if args.classifier_benchmark:
            return benchmark_classifier(get_data(cfg),cfg,args)
        dataset_info=None
        if cfg.profile=='research':
            dataset_root=prepare_cifar100(cfg)
            train=datasets.CIFAR100(str(dataset_root),train=True,download=False)
            test=datasets.CIFAR100(str(dataset_root),train=False,download=False)
            if len(train)!=50000 or len(test)!=10000:raise RuntimeError('Canonical CIFAR-100 counts failed.')
            dataset_info=dict(train_images=len(train),test_images=len(test),root=str(dataset_root))
            del train,test
        preflight=preflight_v5(cfg);seed_all(cfg.seed)
        atomic_save(dict(probe=torch.tensor([5,200])),root/'checkpoint_write_probe.pt')
        if safe_load(root/'checkpoint_write_probe.pt')['probe'].tolist()!=[5,200]:raise RuntimeError('Checkpoint read-back failed.')
        write_json(dict(status='passed',profile=cfg.profile,device=info,data=dataset_info,**preflight),root/'server_preflight.json')
        if args.preflight_only:return dict(preflight_only=True,root=str(root))
        data=get_data(cfg);classifier,clean=v5_import_evaluator(data,cfg,args)
        if args.phase=='classifier':return dict(classifier_clean_validation_accuracy=clean,root=str(root))
        if STOP_REQUESTED:raise KeyboardInterrupt('Stop requested after classifier.')
        if args.phase in ('control','evaluate'):
            path=root/'transceiver'/'selected.pt'
            if not checkpoint_exists(path):raise FileNotFoundError('Train a V5 transceiver first: '+str(path))
            ck=safe_load(path)
            expected=dict(training=performance_spec(cfg),classifier=evaluator_signature(classifier))
            if ck['spec']!=expected:raise RuntimeError('Selected transceiver/evaluator settings changed. Use the original training settings.')
            model=PerformanceJSCC(cfg).to(DEVICE);model.load_state_dict(ck['model']);model.eval()
        else:model=train_performance(data,classifier,cfg)
        if cfg.transceiver_channels_last:model=model.to(memory_format=torch.channels_last)
        v5_model_report(model,data,cfg,args)
        validation,metrics=performance_panel(model,classifier,data,cfg)
        validation.to_csv(root/'selected_validation.csv',index=False);write_json(metrics,root/'selected_validation_metrics.json')
        result=dict(root=str(root),profile=cfg.profile,classifier_clean_validation_accuracy=clean,
                    architecture='asymmetric receiver extension',exact_paper_reproduction=False)
        if args.phase in ('all','control'):
            result['safe_bo']=v5_controller_studies(model,classifier,data,cfg,args)
        if args.phase in ('all','evaluate'):
            result['heldout_evaluation']=v5_final_evaluation(model,classifier,data,cfg,args)
        write_json(result,root/('v5_result_'+args.phase+'.json'))
        print('V5 complete:',json.dumps(result),flush=True);return result



"""V6 transceiver extension; execute after the V5 engine definitions.

The encoder and payload remain prefix slimmable. Receiver WIDTH is independent
of payload rate under the default ``fixed`` policy; receiver DEPTH is selected
independently through ``decoder_mode``. No source image or source feature is
available to the receiver. Architectural capacity is not a quality guarantee.

Pixel reconstruction follows the normalization-free, residual-scaled design
principle of EDSR (Lim et al., CVPRW 2017). Learned subpixel upsampling follows
ESPCN (Shi et al., CVPR 2016). Both are architectural adaptations, not exact
implementations of those papers or of the supplied communication manuscript.
"""


class V6SlimConv(SlimConv):
    """Prefix convolution with fan-in correction for variable active input width.

    A single maximum-width Kaiming initialization otherwise makes a narrow
    prefix have smaller activation variance merely because fewer inputs are
    present. This correction changes neither the transmitted symbols nor their
    power normalization. It is also applied to the received-latent input map.
    """
    def __init__(self, max_in, max_out, kernel=3, stride=1):
        super().__init__(max_in, max_out, kernel=kernel, stride=stride)
        self.max_in = int(max_in)

    def forward(self, x, out):
        result = super().forward(x, int(out))
        if x.shape[1] != self.max_in:
            result = result * math.sqrt(self.max_in / x.shape[1])
        return result


class V6Residual(nn.Module):
    """Normalization-free scaled residual; both convolutions learn immediately."""
    def __init__(self, maximum, residual_scale=.1):
        super().__init__()
        self.conv1 = V6SlimConv(maximum, maximum)
        self.conv2 = V6SlimConv(maximum, maximum)
        self.condition = V5Condition(maximum)
        self.residual_scale = float(residual_scale)
        # Nonzero output weights avoid a zero-gradient first convolution on the
        # first update. Residual scaling controls accumulation across deep paths.
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='linear')

    def forward(self, x, width, snr, c):
        y = self.conv1(x, width)
        y = self.condition(F.silu(y), snr, c)
        return x + self.residual_scale * self.conv2(y, width)


class V6SpatialAttention(V5SpatialAttention):
    """Low-resolution attention with a normalization-free image-feature skip.

    Inheritance only preserves the V5 executed-FLOP hook's type check. No V5
    RMSNorm module or zero-initialized projection is used here.
    """
    def __init__(self, maximum, heads=8):
        nn.Module.__init__(self)
        self.heads = heads
        self.q = V6SlimConv(maximum, maximum, kernel=1)
        self.k = V6SlimConv(maximum, maximum, kernel=1)
        self.v = V6SlimConv(maximum, maximum, kernel=1)
        self.projection = V6SlimConv(maximum, maximum, kernel=1)
        self.condition = V5Condition(maximum)
        self.last_attention_macs = 0

    def forward(self, x, width, snr, c):
        b, _, h, w = x.shape
        assert width % self.heads == 0 and h <= 16 and w <= 16
        y = self.condition(x, snr, c)
        def project(conv):
            return conv(y, width).flatten(2).reshape(
                b, self.heads, width // self.heads, h*w).transpose(-2, -1)
        q, k, v = project(self.q), project(self.k), project(self.v)
        z = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False)
        z = z.transpose(-2, -1).reshape(b, width, h, w)
        self.last_attention_macs = 2 * b * (h*w)**2 * width
        return x + .1 * self.projection(z, width)


class V6RateAdapter(nn.Module):
    """Small receiver-local per-rate correction; receives only channel features."""
    def __init__(self, maximum, rank=16):
        super().__init__()
        self.maximum = int(maximum)
        self.rank = min(max(1, int(rank)), self.maximum)
        self.down = V6SlimConv(self.maximum, self.rank, kernel=1)
        self.up = nn.ModuleDict({str(c): V6SlimConv(self.rank, self.maximum, kernel=1) for c in CS})
        self.affine = nn.Parameter(torch.zeros(len(CS), 2*self.maximum))
        for head in self.up.values():
            nn.init.normal_(head.weight, std=.01)

    def forward(self, x, c):
        width = x.shape[1]
        row = self.affine[int(c)-CS[0]]
        gain = 1. + .1 * torch.tanh(row[:width])
        bias = .1 * torch.tanh(row[self.maximum:self.maximum+width])
        y = x * gain.to(x.dtype)[None, :, None, None] + bias.to(x.dtype)[None, :, None, None]
        return y + .1 * self.up[str(int(c))](F.silu(self.down(x, self.rank)), width)


class V6ModeAdapter(nn.Module):
    """Independent small depth-exit correction; quality does not execute it.

    Freezing the shared encoder/decoder and training only these adapters and
    the corresponding output heads preserves the strong quality path exactly.
    """
    def __init__(self, maximum):
        super().__init__()
        self.rank = min(64, max(1, int(maximum)//4))
        self.down = V6SlimConv(maximum, self.rank, kernel=1)
        self.up = V6SlimConv(self.rank, maximum, kernel=1)
        nn.init.normal_(self.up.weight, std=.01)

    def forward(self, x):
        return x + .1 * self.up(F.silu(self.down(x, self.rank)), x.shape[1])


class DepthAdaptiveJSCC(AsymmetricSlimmableJSCC):
    """Prefix-slimmable transmitter, fixed-width receiver with independent depths.

    ``decoder_mode`` is an explicit receiver control variable. Every advertised
    mode must be trained and profiled; reducing payload rate does not silently
    reduce decoder capacity. ``slimmable`` width remains an explicit ablation.
    No source-derived skip, cached feature, or perfect channel state reaches
    ``decode``. Forward always invokes the physical wireless receiver.
    """
    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.width_max = int(cfg.max_width)
        self.minimum_width_fraction = float(cfg.minimum_width_fraction)
        self.encoder_width_exponent = float(getattr(cfg, 'encoder_width_exponent', .5))
        self.decoder_width_max = int(cfg.decoder_width)
        self.decoder_policy = str(cfg.decoder_policy)
        self.decoder_minimum_fraction = float(cfg.decoder_minimum_fraction)
        self.decoder_stage_maxima = tuple(_v5_round_width(self.decoder_width_max*f, self.decoder_width_max)
                                         for f in (1., .5, .25))
        assert self.decoder_policy in ('fixed', 'slimmable')
        assert 0 < self.minimum_width_fraction <= 1 and self.encoder_width_exponent > 0
        default_quality = tuple(int(n) for n in cfg.decoder_blocks)
        default_modes = {
            'fast': tuple(min(n, d) for n, d in zip(default_quality, (2, 1, 1))),
            'balanced': tuple(min(n, d) for n, d in zip(default_quality, (4, 3, 1))),
            'quality': default_quality,
        }
        requested = getattr(cfg, 'decoder_mode_blocks', None) or default_modes
        self.decoder_mode_blocks = {str(k): tuple(int(v) for v in value) for k, value in requested.items()}
        assert set(self.decoder_mode_blocks) == {'fast', 'balanced', 'quality'}
        quality = self.decoder_mode_blocks['quality']
        assert quality == default_quality, 'decoder_blocks must equal the quality-mode budget.'
        for mode, budget in self.decoder_mode_blocks.items():
            assert len(budget) == 3 and all(1 <= v <= q for v, q in zip(budget, quality)), mode
        assert all(a <= b <= q for a, b, q in zip(self.decoder_mode_blocks['fast'],
                   self.decoder_mode_blocks['balanced'], quality))
        self.decoder_mode = str(getattr(cfg, 'decoder_mode', 'quality'))
        if self.decoder_mode not in self.decoder_mode_blocks:
            raise ValueError('Unknown decoder mode: '+self.decoder_mode)
        self.receiver = cfg.receiver
        self.pilot_symbols = int(cfg.pilot_symbols)
        self.inference_micro = int(cfg.batch)
        self.channels_last = bool(cfg.transceiver_channels_last)
        self.inference_precision = 'bf16' if cfg.amp else 'fp32'
        self.last_decoder_execution = None
        shared = int(cfg.shared_channels)
        self.shared = V6SlimConv(3, shared, kernel=5, stride=2)
        self.encoder_down = V6SlimConv(shared, self.width_max, kernel=5, stride=2)
        self.encoder_condition = V5Condition(self.width_max)
        self.encoder_blocks = nn.ModuleList([V6Residual(self.width_max) for _ in range(cfg.encoder_blocks)])
        self.latent_head = V6SlimConv(self.width_max, 48, kernel=3)
        self.decoder_input = V6SlimConv(48, self.decoder_stage_maxima[0])
        self.decoder_rate_adapter = V6RateAdapter(self.decoder_stage_maxima[0], getattr(cfg, 'rate_adapter_rank', 16))
        self.decoder_conditions = nn.ModuleList([V5Condition(w) for w in self.decoder_stage_maxima])
        self.decoder_groups = nn.ModuleList([
            nn.ModuleList([V6Residual(w) for _ in range(depth)])
            for w, depth in zip(self.decoder_stage_maxima, quality)
        ])
        self.decoder_mode_adapters = nn.ModuleDict({
            mode: nn.ModuleList([V6ModeAdapter(w) for w in self.decoder_stage_maxima])
            for mode in ('fast', 'balanced')
        })
        self.decoder_up = nn.ModuleList([
            V6SlimConv(self.decoder_stage_maxima[i], 4*self.decoder_stage_maxima[i+1])
            for i in range(2)
        ])
        self.attention_enabled = bool(cfg.receiver_attention)
        self.attention8 = V6SpatialAttention(self.decoder_stage_maxima[0]) if self.attention_enabled else None
        self.attention16 = V6SpatialAttention(self.decoder_stage_maxima[1]) if self.attention_enabled else None
        self.decoder_heads = nn.ModuleDict({mode: V6SlimConv(self.decoder_stage_maxima[2], 3)
                                           for mode in self.decoder_mode_blocks})
        for head in self.decoder_heads.values():
            nn.init.xavier_uniform_(head.weight, gain=.1)
        if self.channels_last:
            self.to(memory_format=torch.channels_last)

    def width(self, c):
        assert int(c) == c and c in CS
        fraction = self.minimum_width_fraction + (1-self.minimum_width_fraction)*(float(c)/48.)**self.encoder_width_exponent
        return _v5_round_width(self.width_max*fraction, self.width_max)

    def decoder_widths(self, c):
        assert int(c) == c and c in CS
        fraction = 1. if self.decoder_policy == 'fixed' else self.decoder_minimum_fraction + (1-self.decoder_minimum_fraction)*float(c)/48.
        return tuple(_v5_round_width(w*fraction, w) for w in self.decoder_stage_maxima)

    def set_decoder_mode(self, mode):
        if mode not in self.decoder_mode_blocks:
            raise ValueError('Unknown decoder mode: '+str(mode))
        self.decoder_mode = str(mode)
        return self

    def features(self, x, snr):
        assert x.ndim == 4 and x.shape[1:] == (3, 32, 32), 'Only 32x32 CIFAR images are supported.'
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        # Constant centering has no data-dependent normalization and retains
        # image intensity differences in the transmitter-local source features.
        return F.silu(self.shared(x-.5, len(self.shared.bias)))

    def encode(self, q, c, snr):
        width = self.width(c)
        y = self.encoder_condition(F.silu(self.encoder_down(q, width)), snr, c)
        for block in self.encoder_blocks:
            y = block(y, width, snr, c)
        z = self.latent_head(y, int(c))
        assert z.shape[1:] == (int(c), 8, 8)
        return power_normalize(z)

    def decode(self, z, c, snr):
        assert int(c) == c and c in CS and z.shape[1:] == (int(c), 8, 8)
        mode = self.decoder_mode
        if mode not in self.decoder_mode_blocks:
            raise ValueError('Unknown decoder mode: '+str(mode))
        depths, widths = self.decoder_mode_blocks[mode], self.decoder_widths(c)
        for attention in (self.attention8, self.attention16):
            if attention is not None:
                attention.last_attention_macs = 0
        y = self.decoder_rate_adapter(self.decoder_input(z, widths[0]), c)
        for stage, (blocks, depth, width, condition) in enumerate(zip(
                self.decoder_groups, depths, widths, self.decoder_conditions)):
            if stage:
                y = F.pixel_shuffle(self.decoder_up[stage-1](y, 4*width), 2)
            y = condition(y, snr, c)
            for index in range(depth):
                y = blocks[index](y, width, snr, c)
                if stage == 0 and index == depth//2 and mode != 'fast' and self.attention8 is not None:
                    y = self.attention8(y, width, snr, c)
            if stage == 1 and mode == 'quality' and self.attention16 is not None:
                y = self.attention16(y, width, snr, c)
            if mode != 'quality':
                y = self.decoder_mode_adapters[mode][stage](y)
        self.last_decoder_execution = dict(mode=mode, blocks=depths, widths=widths)
        result = (.5 + self.decoder_heads[mode](y, 3)).float()
        # Training keeps unsaturated reconstruction gradients. Reported image
        # metrics use the same [0,1] projection for every rate/mode and baseline.
        return result if self.training else result.clamp(0., 1.)


PerformanceJSCC = DepthAdaptiveJSCC


"""V6 training: channel-specific quality training, then independently trained depth exits.

Executed after the tested V5 engine and V6 model. All selection uses neural val;
canonical test is never used in a loss, scheduler, early stop or model selection.
"""
from dataclasses import field


@dataclass
class V6Config(V5Config):
    implementation_version: str = '6.0-nf-depth-channel-specific'
    decoder_width: int = 512
    decoder_blocks: tuple = (8, 5, 2)
    minimum_width_fraction: float = .75
    encoder_width_exponent: float = .5
    rate_adapter_rank: int = 16
    decoder_mode: str = 'quality'
    decoder_mode_blocks: dict = field(default_factory=lambda: {
        'fast': (2, 1, 1), 'balanced': (4, 3, 1), 'quality': (8, 5, 2)})
    train_channel: str = 'awgn'
    pretrain_epochs: int = 20
    warmup_epochs: int = 30
    joint_epochs: int = 360
    depth_epochs: int = 60
    semantic_epochs: int = 30
    rates_per_step: int = 2
    early_stop_patience: int = 6
    train_lr: float = 2e-4
    log_mse_blend: float = .15
    distillation_weight: float = .03
    eval_every: int = 10
    effective_batch: int = 512
    val_images: int = 512
    scope: str = 'channel-specific NF receiver + independently trained decoder depth; numerical reproduction unverified'


_v6_base_spec = performance_spec


def performance_spec(cfg):
    result = _v6_base_spec(cfg)
    for key in ('encoder_width_exponent', 'rate_adapter_rank', 'decoder_mode',
                'decoder_mode_blocks', 'train_channel', 'pretrain_epochs',
                'depth_epochs', 'semantic_epochs', 'rates_per_step',
                'early_stop_patience', 'train_lr', 'log_mse_blend'):
        result[key] = getattr(cfg, key)
    return json.loads(json.dumps(result))


def warm_start_performance(model, cfg):
    return dict(source=None, exact=0, expanded=0, exact_resume=False,
                reason='Fresh V6 transceiver; V5 NF/depth architecture is incompatible. V6 exact resumes only.')


def v6_rates(cfg, stage, step, rate_weights):
    if stage['kind'] in ('clean', 'warmup'):
        return [48]
    # Every c6..48 has positive probability. Low-rate benchmarks get explicit
    # supervision from the start rather than only training the large network.
    anchor = [6, 8, 12, 16, 24, 48][step % 6]
    if cfg.rates_per_step == 1:
        return [anchor if step%2 else random.choice(CS)]
    if step % 3:
        other = random.choices(BENCH_CS, weights=rate_weights, k=1)[0]
    else:
        other = random.choice(CS)
    choices = list(dict.fromkeys([anchor, other]))
    while len(choices) < cfg.rates_per_step:
        candidate = random.choice(CS)
        if candidate not in choices:
            choices.append(candidate)
    return choices[:cfg.rates_per_step]


def update_performance(model, ema, opt, scaler, x, y, cfg, classifier, stage, step, rate_weights):
    model.train(); ema.model.eval(); opt.zero_grad(set_to_none=True)
    choices = v6_rates(cfg, stage, step, rate_weights)
    modes = ('fast', 'balanced', 'quality')
    depth_training = stage['kind'] in ('depth', 'semantic')
    n = len(x); total = torch.zeros((), device=DEVICE)
    amp = cfg.amp and DEVICE.type == 'cuda'
    prior_mode = model.decoder_mode; prior_teacher = ema.model.decoder_mode
    try:
        for lo in range(0, n, cfg.batch):
            hi = min(n, lo + cfg.batch)
            xi = x[lo:hi].to(DEVICE, non_blocking=True)
            yi = y[lo:hi].to(DEVICE, non_blocking=True)
            flips = torch.rand(len(xi), device=DEVICE) < .5
            xi = torch.where(flips[:, None, None, None], xi.flip(-1), xi)
            if model.channels_last:
                xi = xi.contiguous(memory_format=torch.channels_last)
            # Strong reconstruction warm start is explicitly channel-free and
            # training-only. Every validation and deployed forward uses radio.
            if stage['kind'] == 'clean':
                snrs = torch.full((len(xi),), 30., device=DEVICE)
            else:
                snrs = ((torch.arange(len(xi), device=DEVICE) + torch.rand(len(xi), device=DEVICE))
                        / len(xi) * (cfg.snr_max_db-cfg.snr_min_db) + cfg.snr_min_db)
                snrs = snrs[torch.randperm(len(xi), device=DEVICE)]
            noise = torch.randn(len(xi), 32*48, 2, device=DEVICE)
            h = torch.randn(len(xi), 1, 2, device=DEVICE) / math.sqrt(2.)
            pn = torch.randn(len(xi), cfg.pilot_symbols, 2, device=DEVICE)
            sem_count = min(cfg.semantic_images, len(xi))
            clean_logits = clean_features = None
            if stage['semantic'] > 0 or stage['feature'] > 0:
                with torch.no_grad():
                    clean_logits, clean_features = classifier_semantics(classifier, xi[:sem_count])
            for index, c in enumerate(choices):
                # All depth exits get direct image targets, including their own
                # heads. Quality is retained throughout depth adaptation.
                mode = random.choice(('fast','balanced') if stage['kind']=='depth' else modes) if depth_training else 'quality'
                model.decoder_mode = mode; ema.model.decoder_mode = 'quality'
                teacher = None
                if depth_training and mode != 'quality' and cfg.distillation_weight > 0:
                    with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=amp):
                        teacher = ema.model(xi, c, snrs, cfg.train_channel, noise[:, :32*c], h, pn).detach().float()
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=amp):
                    if stage['kind'] == 'clean':
                        rec = model.decode(model.encode(model.features(xi, snrs), c, snrs), c, snrs)
                    else:
                        rec = model(xi, c, snrs, cfg.train_channel, noise[:, :32*c], h, pn)
                    errors = mse_each(rec, xi)
                    loss = reconstruction_loss(errors, stage['blend'])
                    if teacher is not None:
                        better = (mse_each(teacher, xi) < errors.detach()).float()
                        loss = loss + cfg.distillation_weight * (mse_each(rec, teacher) * better).mean()
                    if clean_logits is not None:
                        logits, features = classifier_semantics(classifier, rec[:sem_count].float())
                        sem = .5*F.cross_entropy(logits, yi[:sem_count]) + .5*F.kl_div(
                            F.log_softmax(logits/2., 1), F.softmax(clean_logits/2., 1), reduction='batchmean')*4.
                        feat = (features-clean_features).square().sum(1).mean()
                        loss = loss + stage['semantic']*sem + stage['feature']*feat
                    loss = loss * (len(xi)/n) / len(choices)
                scaler.scale(loss).backward(); total += loss.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        scaler.step(opt); scaler.update(); ema.update(model)
        value = float(total.item())
        if not math.isfinite(value):
            raise FloatingPointError('V6 non-finite reconstruction loss')
        return value, True
    finally:
        model.decoder_mode = prior_mode; ema.model.decoder_mode = prior_teacher


def v6_quality_metrics(frame):
    quality = frame[frame.decoder_mode == 'quality']
    if quality.empty:
        quality = frame
    compare = target_metrics(quality)
    # Reconstruction is the primary selection criterion. A classifier deficit
    # cannot dominate and hide all PSNR progress as in a single deficit score.
    score = float(quality.mean_image_psnr_db.mean() + 2.*quality.accuracy.mean())
    other = frame[frame.decoder_mode != 'quality']
    if not other.empty:
        score += .15*float(other.mean_image_psnr_db.mean() + 2.*other.accuracy.mean())
    per_mode={str(mode):dict(mean_psnr_db=float(group.mean_image_psnr_db.mean()),mean_accuracy=float(group.accuracy.mean()))
              for mode,group in frame.groupby('decoder_mode')}
    return dict(selection_score=score, mean_psnr_db=float(quality.mean_image_psnr_db.mean()),
                mean_accuracy=float(quality.accuracy.mean()), per_mode=per_mode,paper_comparison=compare)


@torch.inference_mode()
def performance_panel(model, classifier, data, cfg, full_width=False, include_depth=False):
    model.eval(); prior_mode = model.decoder_mode
    frames = []
    try:
        for mode in (('quality', 'balanced', 'fast') if include_depth else ('quality',)):
            model.decoder_mode = mode
            cs = [48] if full_width else BENCH_CS
            snrs = SNRS
            if mode != 'quality':
                cs = [6, 16, 48]; snrs = [15.]
            if cfg.profile == 'debug':
                cs = [12, 48]; snrs = [15.]
            frame = evaluate_grid(model, classifier, data['val'], cfg, cfg.train_channel,
                                  1, cfg.val_images, cs, snrs)
            frame['decoder_mode'] = mode; frames.append(frame)
    finally:
        model.decoder_mode = prior_mode
    frame = pd.concat(frames, ignore_index=True)
    return frame, v6_quality_metrics(frame)


def run_performance_stage(model, classifier, data, cfg, stage, stop_after_updates=None):
    folder = Path(cfg.root)/'transceiver'/stage['name']; folder.mkdir(parents=True, exist_ok=True)
    last = folder/'last.pt'; best = folder/'best.pt'; done = folder/'completed.json'
    spec = dict(training=performance_spec(cfg), stage=stage, classifier=evaluator_signature(classifier))
    if done.exists() and checkpoint_exists(best):
        ck = safe_load(best)
        if ck['spec'] != spec: raise RuntimeError('V6 completed-stage settings changed')
        model.load_state_dict(ck['model']); model.eval()
        if checkpoint_exists(last):restore_rng(safe_load(last)['rng'])
        return ck['metrics'], pd.read_csv(folder/'best_validation.csv')
    if stage['kind']=='depth':
        # The quality path stays bitwise fixed while shallower exits learn
        # dedicated receiver-local adapters and image heads.
        for name,param in model.named_parameters():
            param.requires_grad_(name.startswith(('decoder_heads.fast.','decoder_heads.balanced.','decoder_mode_adapters.')))
        if not checkpoint_exists(last):
            for mode in ('fast','balanced'):
                model.decoder_heads[mode].load_state_dict(model.decoder_heads['quality'].state_dict())
    else:
        for param in model.parameters():param.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=stage['lr'], weight_decay=1e-6, foreach=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=False)  # H200 BF16 has no FP16 scaler.
    ema = EMA(model, .99)
    epoch=cursor=step=updates=stale=0; total_loss=0.; best_score=-float('inf'); weights=[1.]*4
    latest_metrics = None
    if checkpoint_exists(last):
        ck = safe_load(last)
        if ck['spec'] != spec: raise RuntimeError('V6 stage settings changed: use a new run name')
        model.load_state_dict(ck['model']); ema.model.load_state_dict(ck['ema']); opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        epoch=ck['epoch'];cursor=ck['cursor'];step=ck['step'];total_loss=ck['total_loss']
        best_score=ck['best_score'];stale=ck['stale'];weights=ck['weights'];latest_metrics=ck['latest_metrics']
        restore_rng(ck['rng']); print('V6 resume', stage['name'], 'epoch', epoch+1, 'cursor', cursor, flush=True)
    def save():
        atomic_save(dict(spec=spec, model=cpu_state(model), ema=cpu_state(ema.model), optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), epoch=epoch, cursor=cursor, step=step, total_loss=total_loss,
                         best_score=best_score, stale=stale, weights=weights, latest_metrics=latest_metrics,
                         rng=rng_state()), last)
        print('Checkpoint saved:', last, 'completed_epochs', epoch, 'cursor', cursor, flush=True)
    ds = training_plain_data(data); saved = time.monotonic()
    include_depth = stage['kind'] in ('depth', 'semantic')
    minimum = min(stage['epochs'], 80 if stage['kind']=='joint' else (30 if include_depth else stage['epochs']))
    stopped = False
    if epoch>=minimum and stale>=cfg.early_stop_patience:stopped=True
    while epoch < stage['epochs'] and not stopped:
        tick=time.monotonic(); progress_at=tick;progress_cursor=cursor
        for x,y in epoch_loader(ds, cfg, epoch, cursor):
            loss, _ = update_performance(model, ema, opt, scaler, x,y,cfg,classifier,stage,step,weights)
            step+=1;updates+=1;total_loss+=loss*len(x);cursor+=len(x)
            if updates%20==0 or cursor>=len(ds):
                now=time.monotonic()
                print('V6 progress', stage['name'], 'epoch', epoch+1, 'images', cursor, '/', len(ds),
                      'source_images/s', round((cursor-progress_cursor)/max(now-progress_at,1e-9),1),
                      'loss', round(loss,6), flush=True)
                progress_at=now;progress_cursor=cursor
            if time.monotonic()-saved >= cfg.checkpoint_minutes*60:
                save();saved=time.monotonic()
            if STOP_REQUESTED:
                save();raise KeyboardInterrupt('V6 saved at a completed optimizer update')
            if stop_after_updates is not None and updates>=stop_after_updates:
                save();raise InterruptedError('V6 deliberate resume test')
        training_seconds = time.monotonic()-tick
        validation_seconds=0.; current_score=None; source=None
        if epoch==0 or (epoch+1)%cfg.eval_every==0 or epoch+1==stage['epochs']:
            vb=time.monotonic(); candidates=[]
            # Both raw and EMA are measured. EMA smoothing is not assumed best.
            for source_name, candidate in [('raw',model),('ema',ema.model)]:
                candidate.decoder_mode='quality'
                frame, metrics = performance_panel(candidate,classifier,data,cfg,
                    full_width=stage['kind'] in ('clean','warmup'),include_depth=include_depth)
                frame.to_csv(folder/f'validation_{epoch+1:04d}_{source_name}.csv',index=False)
                candidates.append((metrics['selection_score'],source_name,candidate,frame,metrics))
            current_score,source,candidate,frame,latest_metrics=max(candidates,key=lambda item:item[0])
            # A named current result is overwritten only after a complete validation.
            frame.to_csv(folder/'latest_validation.csv',index=False)
            for i,c in enumerate(BENCH_CS):
                f=frame[(frame.c==c)&(frame.decoder_mode=='quality')]
                if len(f) and 'psnr_gap_db' in f:
                    weights[i]=min(4.,1.+max(0.,-float(f.psnr_gap_db.mean()))/3.)
            if current_score>best_score+1e-4:
                best_score=current_score;stale=0
                atomic_save(dict(spec=spec,model=cpu_state(candidate),metrics=latest_metrics,
                                 source=source,epoch=epoch+1),best)
                frame.to_csv(folder/'best_validation.csv',index=False)
            else: stale+=1
            scheduler.step(current_score)
            validation_seconds=time.monotonic()-vb
            print('V6_VALIDATION', json.dumps(dict(stage=stage['name'],epoch=epoch+1,current_score=current_score,
                  best_score=best_score,source=source,stale_checks=stale,**latest_metrics)), flush=True)
        row=dict(epoch=epoch+1,loss=total_loss/max(cursor,1),training_seconds=training_seconds,
                 validation_seconds=validation_seconds,current_selection_score=current_score,
                 best_selection_score=best_score,lr=opt.param_groups[0]['lr'],latest_validation=latest_metrics)
        with (folder/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print('V6_EPOCH',json.dumps(row),flush=True)
        epoch+=1;cursor=0;total_loss=0.;save();saved=time.monotonic()
        if epoch>=minimum and stale>=cfg.early_stop_patience:
            stopped=True;print('V6 early stop:',stage['name'],'after',epoch,'epochs',flush=True);break
    ck=safe_load(best);model.load_state_dict(ck['model']);model.decoder_mode='quality';model.eval()
    for param in model.parameters():param.requires_grad_(True)
    write_json(dict(completed_epochs=epoch,early_stopped=stopped,budget=stage['epochs'],selected_epoch=ck['epoch'],
                    selected_source=ck['source'],metrics=ck['metrics']),done)
    return ck['metrics'],pd.read_csv(folder/'best_validation.csv')


def train_performance(data,classifier,cfg):
    model=PerformanceJSCC(cfg).to(DEVICE);folder=Path(cfg.root)/'transceiver';folder.mkdir(parents=True,exist_ok=True)
    spec=dict(training=performance_spec(cfg),classifier=evaluator_signature(classifier));selected=folder/'selected.pt'
    if checkpoint_exists(selected):
        ck=safe_load(selected)
        if ck['spec']!=spec:raise RuntimeError('V6 selected model settings changed')
        model.load_state_dict(ck['model']);model.eval();return model
    write_json(warm_start_performance(model,cfg),folder/'initialization.json')
    stages=[make_stage('clean_pretrain','clean',cfg.pretrain_epochs,cfg.train_lr),
            make_stage('radio_warmup','warmup',cfg.warmup_epochs,cfg.train_lr),
            make_stage('quality_joint','joint',cfg.joint_epochs,cfg.train_lr,cfg.log_mse_blend),
            make_stage('depth_adapt','depth',cfg.depth_epochs,cfg.train_lr*.25,cfg.log_mse_blend)]
    prior_frame=None; choices=[]
    for stage in stages:
        if stage['epochs']<=0:continue
        metrics,prior_frame=run_performance_stage(model,classifier,data,cfg,stage)
        choices.append(dict(stage=stage['name'],metrics=metrics))
    choice='depth_adapt' if cfg.depth_epochs>0 else 'quality_joint'
    if cfg.semantic_epochs>0:
        base=cpu_state(model);base_metrics=v6_quality_metrics(prior_frame)
        stage=make_stage('semantic_polish','semantic',cfg.semantic_epochs,2e-5,cfg.log_mse_blend,3e-4,0.)
        metrics,frame=run_performance_stage(model,classifier,data,cfg,stage)
        keys=['channel','c','snr_db','decoder_mode']
        delta=frame.set_index(keys).mean_image_psnr_db-prior_frame.set_index(keys).mean_image_psnr_db
        qdelta=delta[delta.index.get_level_values('decoder_mode')=='quality']
        passed=bool(qdelta.mean()>=-.1 and qdelta.quantile(.1)>=-.3 and delta.mean()>=-.1
                    and metrics['selection_score']>=base_metrics['selection_score'])
        choices.append(dict(stage='semantic_polish',metrics=metrics,mean_psnr_change=float(delta.mean()),
                            quality_mean_psnr_change=float(qdelta.mean()),passes_psnr_guard=passed))
        if passed:choice='semantic_polish'
        else:model.load_state_dict(base)
    model.eval();model.decoder_mode='quality'
    write_json(dict(stages=choices,selected=choice),folder/'stage_selection.json')
    atomic_save(dict(model=cpu_state(model),spec=spec,selected=choice,digest=model_digest(model)),selected)
    return model


"""V6 server/control integration, appended after model + training modules."""
from v6_control import (JointAction, JointBOConfig, JointSafeBOEpisode,
                        freeze_joint_diagnostic_thresholds)

_v6_parent_parser = server_parser


def server_parser():
    p = _v6_parent_parser()
    p.description = 'BPASDC V6: channel-specific slimmable encoder and independent receiver depth'
    p.add_argument('--train-channel', choices=CHANNELS, default='awgn')
    p.add_argument('--encoder-exponent', type=float, default=.5)
    p.add_argument('--rate-adapter-rank', type=int, default=16)
    p.add_argument('--pretrain-epochs', type=int, default=20)
    p.add_argument('--depth-epochs', type=int, default=60)
    p.add_argument('--semantic-epochs', type=int, default=30)
    p.add_argument('--rates-per-step', type=int, default=2)
    p.add_argument('--train-lr', type=float, default=2e-4)
    p.add_argument('--early-stop-patience', type=int, default=6)
    p.add_argument('--validation-every', type=int, default=10)
    p.add_argument('--transceiver-benchmark', action='store_true')
    p.add_argument('--profile-transceiver', action='store_true')
    p.add_argument('--bo-depth-length-scale', type=float, default=.4)
    p.add_argument('--bo-latency-cost-weight', type=float, default=.05)
    p.add_argument('--bo-target-mode', choices=['fast','balanced','quality'], default='balanced')
    p.set_defaults(decoder_width=512, encoder_floor=.75, effective_batch=512,
                   distillation_weight=.03, warmup_epochs=30, joint_epochs=360,
                   validation_images=512, bo_channels=None, min_clean_accuracy=.84,
                   benchmark_batches='64,128,256', benchmark_steps=10, benchmark_warmup=3,
                   run_name=None, decoder_policy='fixed', bo_tag='joint_rate_depth_v1')
    return p


_v6_parent_resolve = resolve_server_paths


def resolve_server_paths(args):
    if args.run_name is None:
        args=copy.copy(args)
        tag=re.sub(r'[^A-Za-z0-9_-]','_',str(args.gpu))
        args.run_name=f'v6_{args.profile}_{args.train_channel}_h200_gpu{tag}'
    return _v6_parent_resolve(args)


def server_config(args):
    paths=resolve_server_paths(args)
    if args.early_stop_patience<1 or args.validation_every<1 or args.validation_images<2:
        raise ValueError('Invalid requested validation/early-stop settings')
    if args.rate_adapter_rank<1 or args.benchmark_steps<1 or args.benchmark_warmup<0:
        raise ValueError('Invalid adapter rank or benchmark budget')
    if min(args.pretrain_epochs,args.warmup_epochs,args.depth_epochs,args.semantic_epochs)<0 or args.joint_epochs<1 or args.depth_epochs<1:
        raise ValueError('Invalid requested training budgets')
    if args.decoder_policy != 'fixed':
        raise ValueError('V6 preserves receiver width; use independent decoder depth instead of --decoder-policy slimmable.')
    cfg=V6Config(profile=args.profile, root=str(paths['root']),legacy_root=str(paths['legacy']),
        cifar100_path=str(args.data.expanduser()),cifar_cache_root=str(paths['cache']),
        receiver=args.receiver,batch=args.micro_batch,controller_batch=args.controller_batch,
        controller_runs=args.controller_runs,controller_rounds=args.controller_rounds,
        tta_search=not args.no_tta,link_context=True,known_channel_context=False,
        full_table_ii=not args.preview_table,final_test_images=args.test_images,test_repeats=args.test_repeats,
        workers=args.workers,max_width=args.encoder_width,minimum_width_fraction=args.encoder_floor,
        encoder_width_exponent=args.encoder_exponent,rate_adapter_rank=args.rate_adapter_rank,
        decoder_width=args.decoder_width,decoder_policy='fixed',receiver_attention=not args.no_receiver_attention,
        effective_batch=args.effective_batch,distillation_weight=args.distillation_weight,
        train_channel=args.train_channel,pretrain_epochs=args.pretrain_epochs,
        warmup_epochs=args.warmup_epochs,joint_epochs=args.joint_epochs,depth_epochs=args.depth_epochs,
        semantic_epochs=args.semantic_epochs,rates_per_step=args.rates_per_step,train_lr=args.train_lr,
        early_stop_patience=args.early_stop_patience,eval_every=args.validation_every,val_images=args.validation_images)
    cfg=install_fast_runtime(args,configure_v5(cfg,args.budget))
    # Restore V6 budgets after inherited quick/debug normalization.
    if cfg.profile=='debug':
        cfg.pretrain_epochs=cfg.warmup_epochs=cfg.joint_epochs=cfg.depth_epochs=cfg.semantic_epochs=1
        cfg.decoder_mode_blocks={'fast':(1,1,1),'balanced':(2,1,1),'quality':(2,2,1)}
        cfg.decoder_blocks=(2,2,1);cfg.effective_batch=4
        cfg.decoder_width=16;cfg.rate_adapter_rank=4;cfg.receiver_attention=False
        cfg.early_stop_patience=2;cfg.eval_every=1
    else:
        if args.budget=='quick':
            cfg.pretrain_epochs=5;cfg.warmup_epochs=10;cfg.joint_epochs=80;cfg.depth_epochs=20;cfg.semantic_epochs=10
        else:
            cfg.pretrain_epochs=args.pretrain_epochs;cfg.warmup_epochs=args.warmup_epochs
            cfg.joint_epochs=args.joint_epochs;cfg.depth_epochs=args.depth_epochs;cfg.semantic_epochs=args.semantic_epochs
        if args.micro_batch==0:
            cfg.batch=256 if torch.cuda.get_device_properties(0).total_memory/2**30>=100 else 32
        cfg.eval_every=args.validation_every
    cfg.classifier_warmup_epochs=args.classifier_warmup_epochs if cfg.profile=='research' else 0
    cfg.classifier_bn_batches=args.classifier_bn_batches if cfg.profile=='research' else 2
    cfg.cache_transceiver_gpu=bool(args.cache_transceiver_gpu and cfg.profile=='research' and DEVICE.type=='cuda')
    if args.bo_channels is None:args.bo_channels=cfg.train_channel
    if args.bo_channels != cfg.train_channel:
        raise ValueError('V6 trains each channel separately. --bo-channels must equal --train-channel.')
    if not 0<cfg.minimum_width_fraction<=1 or not 0<cfg.encoder_width_exponent<=2:
        raise ValueError('Invalid encoder width rule')
    if cfg.rates_per_step<1 or cfg.rates_per_step>6 or cfg.effective_batch<2 or cfg.train_lr<=0:
        raise ValueError('Invalid training batch/rates/LR')
    if min(cfg.pretrain_epochs,cfg.warmup_epochs,cfg.depth_epochs,cfg.semantic_epochs)<0 or cfg.joint_epochs<1 or cfg.depth_epochs<1:
        raise ValueError('V6 needs positive quality_joint and depth_adapt budgets to train every exit')
    if cfg.early_stop_patience<1 or cfg.eval_every<1 or cfg.val_images<2:
        raise ValueError('Invalid validation/early-stop settings')
    if args.bo_beta<1.96 or args.bo_length_scale<=0 or args.bo_depth_length_scale<=0:
        raise ValueError('Invalid GP uncertainty/length scales')
    if args.bo_seed_repeats<2 or args.bo_calibration_repeats<1 or args.symbol_rate<=0 or args.latency_repeats<2:
        raise ValueError('Invalid controller measurement settings')
    if not 0<=args.min_clean_accuracy<=1 or not 0<args.bo_accuracy<1 or not 6<args.bo_diagnostic_target<48:
        raise ValueError('Invalid accuracy or diagnostic target')
    if args.bo_timing_guard<0 or args.bo_latency_cost_weight<0:
        raise ValueError('Invalid latency guard/cost')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',args.bo_tag) or '..' in args.bo_tag:
        raise ValueError('--bo-tag must be a single directory name')
    return cfg,paths


def v6_actions(cfg):
    maximum=sum(cfg.decoder_mode_blocks['quality'])
    return tuple(JointAction(c,mode,sum(cfg.decoder_mode_blocks[mode])/maximum)
                 for mode in ('fast','balanced','quality') for c in CS)


class V6Measurement(V5Measurement):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.actions={a.key:a for a in v6_actions(self.cfg)}
    @torch.inference_mode()
    def __call__(self,action,seed):
        action=self.actions[str(action)]
        prior=self.model.decoder_mode;self.model.decoder_mode=action.mode
        try:
            result=super().__call__(action.c,seed)
            result['provenance'].update(action=action.key,decoder_mode=action.mode,
                decoder_blocks=list(self.cfg.decoder_mode_blocks[action.mode]),encoder_width=self.model.width(action.c))
            return result
        finally:self.model.decoder_mode=prior


def v6_calibration(model,classifier,data,cfg,args,snr,folder):
    path=folder/'frozen_calibration.json'
    spec=_v5_measurement_digest(cfg,args,model,classifier)
    spec.update(version='v6_joint_2d',depth_length_scale=args.bo_depth_length_scale,
                modes=cfg.decoder_mode_blocks,mode_target=args.bo_target_mode,snr_db=snr,
                latency_cost_weight=args.bo_latency_cost_weight)
    spec=json.loads(json.dumps(spec))
    if path.exists():
        result=json.loads(path.read_text(encoding='utf-8'))
        if result['spec']!=spec:raise RuntimeError('V6 controller calibration changed: use a new --bo-tag')
        return result
    ids=panel_indices(data['gp_fit'],min(cfg.controller_batch,len(data['gp_fit'])),cfg.seed+1500)
    measurement=V6Measurement(model,classifier,data['gp_fit'],ids,cfg,args,cfg.train_channel,snr,'threshold_validation_gp_fit')
    anchors=[a for a in v6_actions(cfg) if a.c in (6,args.bo_diagnostic_target,48)]
    records={}
    for i,action in enumerate(anchors):
        records[action.key]=[measurement(action.key,cfg.seed+120000+i*100+j)
                             for j in range(1 if cfg.profile=='debug' else args.bo_calibration_repeats)]
    means=np.asarray([aggregate_measurements(v)['mean'] for v in records.values()])
    errors=np.asarray([aggregate_measurements(v)['sem'] for v in records.values()])
    scales=np.maximum([2.,.05,.05],.5*np.ptp(means,axis=0)+2*np.median(errors,axis=0))
    timing_guard=max(.25,args.bo_timing_guard*float(np.max(means[:,2]+args.bo_beta*errors[:,2])))
    strict=(args.bo_psnr,args.bo_accuracy,args.bo_delay_ms)
    diagnostic=freeze_joint_diagnostic_thresholds(records,target_action=f'c{args.bo_diagnostic_target}_{args.bo_target_mode}',
        strict_thresholds=strict,confidence_sigma=args.bo_beta,latency_slack_ms=timing_guard,
        latency_anchor='c48_quality',
        provenance=dict(split='gp_fit',source_cohort=measurement.cohort,frozen_before_episode=True,
                        canonical_test_used=False,purpose='diagnostic frontier; not paper performance'))
    result=dict(spec=spec,records=records,diagnostic=diagnostic,strict_thresholds=list(strict),
                gp_prior=dict(mean=np.median(means,axis=0).tolist(),output_scale=scales.tolist(),
                              source='nine sparse validation anchors; no online response prefill',
                              fitted_on_test=False,response_observations_prefilled=0))
    write_json(result,path);return result


def v6_controller_studies(model,classifier,data,cfg,args):
    root=Path(cfg.root)/'safe_bo'/args.bo_tag;root.mkdir(parents=True,exist_ok=True)
    snrs=[float(v) for v in args.bo_snrs.split(',')]
    if cfg.profile=='debug':snrs=[15.]
    studies=['paper','diagnostic'] if args.bo_study=='both' else [args.bo_study]
    summaries=[]
    for snr in snrs:
        context_root=root/f'{cfg.train_channel}_snr{snr:g}';context_root.mkdir(parents=True,exist_ok=True)
        calibration=v6_calibration(model,classifier,data,cfg,args,snr,context_root)
        for run in range(cfg.controller_runs):
            ids=panel_indices(data['gp_cal'],min(cfg.controller_batch,len(data['gp_cal'])),cfg.seed+4000+run*101)
            evaluator=V6Measurement(model,classifier,data['gp_cal'],ids,cfg,args,cfg.train_channel,snr,'controller_validation_gp_cal')
            for study in studies:
                thresholds=calibration['strict_thresholds'] if study=='paper' else calibration['diagnostic']['thresholds']
                bo=JointBOConfig(actions=v6_actions(cfg),thresholds=tuple(thresholds),seed_actions=('c48_quality',),
                    confidence_sigma=args.bo_beta,length_scale=(args.bo_length_scale,args.bo_depth_length_scale),
                    seed_confidence_sigma=max(3.2,args.bo_beta),latency_scope=args.bo_latency_scope,
                    output_scale=tuple(calibration['gp_prior']['output_scale']),prior_mean=tuple(calibration['gp_prior']['mean']),
                    seed_repeats=2 if cfg.profile=='debug' else args.bo_seed_repeats,
                    threshold_provenance=dict(study=study,frozen_before_episode=True,canonical_test_used=False),
                    prior_provenance=calibration['gp_prior'],latency_cost_weight=args.bo_latency_cost_weight,
                    seed=cfg.seed+run*101+int(snr*10))
                episode_root=context_root/study/f'run_{run:03d}'
                episode=JointSafeBOEpisode(bo,evaluator.context(),evaluator,episode_root)
                episode.run(cfg.controller_rounds,validation_evaluator=evaluator,stop_callback=lambda:STOP_REQUESTED)
                if STOP_REQUESTED:raise KeyboardInterrupt('V6 BO saved between actual measurements')
                episode.render(animate=not args.no_animation)
                summary=episode.summary();summary.update(channel=cfg.train_channel,snr_db=snr,study=study,run=run,
                    directory=str(episode_root),thresholds=thresholds,profile=cfg.profile,exact_paper_reproduction=False,
                    latency_scope=args.bo_latency_scope,canonical_test_used_for_selection=False)
                key=summary.get('recommended_action')
                if key is not None:
                    test_ids=panel_indices(data['test'],min(cfg.controller_batch,len(data['test'])),cfg.seed+23000+run*17)
                    audit=V6Measurement(model,classifier,data['test'],test_ids,cfg,args,cfg.train_channel,snr,'canonical_test_post_episode_audit')
                    measured=audit(key,cfg.seed+24000+run*17)
                    write_json(measured,episode_root/'heldout_test_audit.json')
                    summary['test_audit']=measured
                summaries.append(summary)
                pd.json_normalize(summaries).to_csv(root/'study_summary.csv',index=False)
                print('V6_SAFE_BO',json.dumps(summary),flush=True)
    return summaries


def v6_final_evaluation(model,classifier,data,cfg,args):
    folder=Path(cfg.root)/'evaluation';folder.mkdir(parents=True,exist_ok=True)
    frames=[];prior=model.decoder_mode
    try:
        for mode in ('quality','balanced','fast'):
            model.decoder_mode=mode
            cs=BENCH_CS if cfg.full_table_ii else (12,24,48)
            snrs=SNRS
            if cfg.profile=='debug':cs=(12,48);snrs=(15.,)
            frame=evaluate_grid(model,classifier,data['test'],cfg,cfg.train_channel,
                cfg.test_repeats,cfg.final_test_images,cs,snrs)
            frame['decoder_mode']=mode;frames.append(frame)
    finally:model.decoder_mode=prior
    frame=pd.concat(frames,ignore_index=True);frame.to_csv(folder/'heldout_test_grid.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for (mode,c),group in frame.groupby(['decoder_mode','c']):
        axes[0].plot(group.snr_db,group.mean_image_psnr_db,marker='o',label=f'{mode} c={c}')
        axes[1].plot(group.snr_db,group.accuracy,marker='o',label=f'{mode} c={c}')
    for ax in axes:ax.set_xlabel('Nominal SNR (dB)');ax.grid(alpha=.2);ax.legend(fontsize=6,ncol=2)
    axes[0].set_ylabel('Mean image PSNR (dB)');axes[1].set_ylabel('Accuracy')
    fig.tight_layout();fig.savefig(folder/'heldout_test_grid.png',dpi=150);plt.close(fig)
    q=frame[(frame.decoder_mode=='quality') & frame.c.isin(BENCH_CS)]
    full=cfg.profile=='research' and len(q)==20 and cfg.final_test_images>=10000 and cfg.test_repeats>=3
    met=bool(len(q) and 'psnr_gap_db' in q and (q.psnr_gap_db>=-.3).all() and (q.accuracy_gap>=-.01).all())
    result=dict(profile=cfg.profile,channel=cfg.train_channel,full_channel_comparison_protocol=bool(full),
        measured_subset_targets_met=met,paper_quality_targets_met_this_channel=bool(full and met),
        exact_paper_reproduction=False,canonical_test_used_for_selection=False,
        architecture='normalization-free depth-adaptive receiver; slimmable encoder',
        images=min(cfg.final_test_images,len(data['test'])),channel_repeats=cfg.test_repeats)
    write_json(result,folder/'evaluation_summary.json');return result


def v6_model_report(model,data,cfg,args):
    folder=Path(cfg.root)/'architecture';folder.mkdir(parents=True,exist_ok=True)
    rows=[];prior=model.decoder_mode
    for mode in ('fast','balanced','quality'):
        model.decoder_mode=mode
        for c in (6,12,24,48):
            rows.append(dict(mode=mode,c=c,payload_ratio=c/96.,encoder_width=model.width(c),
                decoder_widths=list(model.decoder_widths(c)),blocks=list(cfg.decoder_mode_blocks[mode]),
                executed_conv_attention_flops=active_flops(model,c),quality_measured=False))
    model.decoder_mode=prior
    pd.DataFrame(rows).to_csv(folder/'depth_compute.csv',index=False)
    report=dict(version=cfg.implementation_version,parameters=sum(p.numel() for p in model.parameters()),
        cfg=performance_spec(cfg),decoder_width_independent_of_rate=True,decoder_depth_independent_of_rate=True,
        encoder_width_rule='round8(max_width * (floor + (1-floor)*(c/48)**exponent))',
        payload_complex_symbols='32*c',pilots=model.pilot_symbols if model.receiver=='pilot_mmse' else 0,
        rate='c/96; total transmitted ratio includes pilots',exact_paper_reproduction=False,
        quality_advantage_over_v5_or_padc_established=False,
        compute_scope='executed convolution + attention FLOPs; actual batch-one timings in BO records')
    write_json(report,folder/'model_card.json');return report


def v6_benchmark(data,cfg,args):
    folder=Path(cfg.root)/'benchmark';folder.mkdir(parents=True,exist_ok=True)
    rows=[];batches=[int(v) for v in args.benchmark_batches.split(',')]
    if not batches or min(batches)<1:raise ValueError('Benchmark micro batches must be positive')
    for batch in batches:
        local=copy.deepcopy(cfg);local.batch=batch
        model=PerformanceJSCC(local).to(DEVICE);ema=EMA(model,.99)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.train_lr,foreach=True)
        scaler=torch.amp.GradScaler('cuda',enabled=False)
        ds=training_plain_data(data);items=[ds[i%len(ds)] for i in range(cfg.effective_batch)]
        x=torch.stack([v[0] for v in items]).to(DEVICE);y=torch.as_tensor([v[1] for v in items],device=DEVICE)
        stage=make_stage('benchmark_private','joint',1,cfg.train_lr,cfg.log_mse_blend)
        try:
            for step in range(args.benchmark_warmup):
                update_performance(model,ema,opt,scaler,x,y,local,None,stage,step,[1.]*4)
            if DEVICE.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            for step in range(args.benchmark_steps):
                update_performance(model,ema,opt,scaler,x,y,local,None,stage,step,[1.]*4)
            if DEVICE.type=='cuda':torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            row=dict(micro_batch=batch,effective_batch=cfg.effective_batch,steps=args.benchmark_steps,
                seconds=seconds,source_images_per_second=cfg.effective_batch*args.benchmark_steps/seconds,
                estimated_train_epoch_seconds=45000/(cfg.effective_batch*args.benchmark_steps/seconds),
                peak_gib=torch.cuda.max_memory_allocated()/2**30 if DEVICE.type=='cuda' else None,
                private_model=True,canonical_test_used=False,status='passed')
        except torch.cuda.OutOfMemoryError:
            row=dict(micro_batch=batch,status='out_of_memory',private_model=True)
        rows.append(row);print('V6_BENCHMARK',json.dumps(row),flush=True)
        del model,ema,opt,x,y
        if DEVICE.type=='cuda':torch.cuda.empty_cache()
    if args.profile_transceiver:
        local=copy.deepcopy(cfg);local.batch=min(cfg.batch,cfg.effective_batch)
        model=PerformanceJSCC(local).to(DEVICE);ema=EMA(model,.99)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.train_lr,foreach=True);scaler=torch.amp.GradScaler('cuda',enabled=False)
        ds=training_plain_data(data);items=[ds[i%len(ds)] for i in range(cfg.effective_batch)]
        x=torch.stack([v[0] for v in items]).to(DEVICE);y=torch.as_tensor([v[1] for v in items],device=DEVICE)
        activities=[torch.profiler.ProfilerActivity.CPU]
        if DEVICE.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities,record_shapes=True,profile_memory=True) as prof:
            for step in range(3):update_performance(model,ema,opt,scaler,x,y,local,None,
                make_stage('profile_private','joint',1,cfg.train_lr),step,[1.]*4)
        prof.export_chrome_trace(str(folder/'transceiver_trace.json'))
        (folder/'operator_summary.txt').write_text(prof.key_averages().table(
            sort_by='self_cuda_time_total' if DEVICE.type=='cuda' else 'self_cpu_time_total',row_limit=35),encoding='utf-8')
    write_json(rows,folder/'throughput.json');return rows


def run_server(args,selection):
    info=verify_torch_device(args,selection);cfg,paths=server_config(args)
    root=paths['root'];root.mkdir(parents=True,exist_ok=True)
    with server_run_lock(root),server_log(root):
        spec=performance_spec(cfg);spec_path=root/'training_settings.json'
        if spec_path.exists() and json.loads(spec_path.read_text(encoding='utf-8'))!=spec:
            raise RuntimeError('V6 training settings changed. Use a new --run-name; prior runs are preserved.')
        write_json(spec,spec_path);write_json(asdict(cfg),root/'config.json')
        write_json({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},root/'server_arguments.json')
        write_json(info,root/('environment_'+time.strftime('%Y%m%d_%H%M%S')+'.json'))
        print('V6 project:',paths['project'],'\nDataset:',args.data,'\nResults:',root,flush=True)
        print('V6 channel:',cfg.train_channel,'fixed receiver width, independently trained fast/balanced/quality depths',flush=True)
        seed_all(cfg.seed)
        if cfg.profile=='research':prepare_cifar100(cfg)
        preflight=preflight_v5(cfg);seed_all(cfg.seed)
        atomic_save(dict(probe=torch.tensor([6,200])),root/'checkpoint_write_probe.pt')
        if safe_load(root/'checkpoint_write_probe.pt')['probe'].tolist()!=[6,200]:raise RuntimeError('Checkpoint read-back failed')
        write_json(dict(status='passed',device=info,**preflight),root/'server_preflight.json')
        if args.preflight_only:return dict(preflight_only=True,root=str(root))
        data=get_data(cfg)
        if args.transceiver_benchmark or args.profile_transceiver:return v6_benchmark(data,cfg,args)
        if args.classifier_benchmark:return benchmark_classifier(data,cfg,args)
        classifier,clean=v5_import_evaluator(data,cfg,args)
        print('V6 classifier clean validation accuracy:',clean,flush=True)
        if args.phase=='classifier':return dict(classifier_clean_validation_accuracy=clean,root=str(root))
        if STOP_REQUESTED:raise KeyboardInterrupt('Stop requested after classifier')
        if args.phase in ('control','evaluate'):
            selected=root/'transceiver'/'selected.pt'
            if not checkpoint_exists(selected):raise FileNotFoundError('Train the V6 transceiver first: '+str(selected))
            ck=safe_load(selected);expected=dict(training=spec,classifier=evaluator_signature(classifier))
            if ck['spec']!=expected:raise RuntimeError('Selected transceiver/evaluator settings changed')
            model=PerformanceJSCC(cfg).to(DEVICE);model.load_state_dict(ck['model']);model.eval()
        else:model=train_performance(data,classifier,cfg)
        v6_model_report(model,data,cfg,args)
        validation,metrics=performance_panel(model,classifier,data,cfg,include_depth=True)
        validation.to_csv(root/'selected_validation.csv',index=False);write_json(metrics,root/'selected_validation_metrics.json')
        result=dict(root=str(root),profile=cfg.profile,channel=cfg.train_channel,
                    classifier_clean_validation_accuracy=clean,exact_paper_reproduction=False)
        if args.phase in ('all','control'):result['safe_bo']=v6_controller_studies(model,classifier,data,cfg,args)
        if args.phase in ('all','evaluate'):result['heldout_evaluation']=v6_final_evaluation(model,classifier,data,cfg,args)
        write_json(result,root/('v6_result_'+args.phase+'.json'))
        print('V6_COMPLETE',json.dumps(result),flush=True);return result
