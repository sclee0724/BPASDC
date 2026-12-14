"""Predeclared high-R safety seeds. No response-grid/prior-shape lookup."""
from pathlib import Path
import numpy as np
from v90_online import OnlineView as OriginalView
from v901_online import NeuralBackend,AnalyticBackend
from v89_online import average_samples,encode_sample,decode_sample,seed_for
from v76_io import read,write
from v80_common import immutable,pair_for_snr
from lab_data import certificate,digest

VARIANTS=('baseline','max_repeat','diverse')


def qualify_pool(backend,snr,args,stop=lambda:False):
    """Only fixed high-R anchors; each complete cell persists before next one."""
    root=args.output/'calibration'/f'snr{snr:g}'
    indices=backend.roles['guard']
    cs=sorted(set(args.anchor_cs)|{48})
    spec=dict(version=903,model_digest=backend.selected,source_kind=backend.kind,
        ids=[backend.ids[i] for i in indices],cs=cs,anchor_draws=args.guard_draws,
        max_repeat_draws=args.guard_draws*len(cs),seed=args.seed,
        beta=3.2,scope='Fixed high-R safety qualification, not GP prior fitting or reference-curve input')
    immutable(root/'qualification_manifest.json',spec);pool={}
    for context in pair_for_snr(snr):
        pool[context]={}
        for c in cs:
            for mode in ('quality','balanced','slim'):
                key=f'c{c}_{mode}';panels=[]
                count=args.guard_draws*len(cs) if c==48 else args.guard_draws
                for d in range(count):
                    if stop():raise KeyboardInterrupt('Stopped during safety qualification')
                    path=root/'panels'/context/key/f'draw_{d:03d}.json'
                    if path.exists():sample=decode_sample(read(path))
                    else:
                        sample=backend.measure(context,key,'guard',indices,
                            ['guard',args.seed,snr,context,d],
                            meta=dict(purpose='high_R_safety_qualification',qualification_draw=d,
                                qualification_scope='High-R seeds only; never a lower-rate response grid'))
                        sample.pop('cqi',None);write(encode_sample(sample),path)
                    if tuple(sample['ids'])!=tuple(spec['ids']):raise ValueError('Qualification image cohort changed')
                    panels.append(sample)
                pool[context][key]=panels
    return pool


def variant_guard(pool,job):
    variant=job['initialization_variant']
    if variant not in VARIANTS:raise ValueError('Unknown initialization variant')
    cs=job['anchor_cs'] if variant=='diverse' else [48]
    draws=job['anchor_draws']*(len(job['anchor_cs']) if variant=='max_repeat' else 1)
    contexts=list(dict.fromkeys(c for _,c in job['schedule']))
    certificates={};keys=[];logical=0;qualification_violations=0
    for c in cs:
        for mode in ('quality','balanced','slim'):
            key=f'c{c}_{mode}';cc=[]
            for ctx in contexts:
                panels=pool[ctx][key][:draws];logical+=len(panels)
                p,a,d=job['thresholds']
                qualification_violations+=sum(float(s['values'][:,0].mean())<p or float(s['values'][:,1].mean())<a or s['latency']>d for s in panels)
                cc.append(dict(context=ctx,**certificate(average_samples(panels),job['thresholds'],3.2)))
            certificates[key]=cc
            if all(v['passed'] for v in cc):keys.append(key)
    return dict(passed='c48_quality' in keys,key='c48_quality',keys=keys,certificates=certificates,
        initialization_variant=variant,qualification_queries=logical,
        qualification_batch_mean_violations=int(qualification_violations),
        rejected_initial_candidates=[k for k in certificates if k not in keys],
        qualification_images=logical*len(next(iter(next(iter(pool.values())).values()))[0]['ids']),
        scope='Same beta3.2 quality/latency checks over the declared channel envelope; only actually passed high-R seeds are admissible')


def warmup_schedule(guard,job):
    k=job['seed_draws'];keys=guard['keys']
    out=[(key,t) for key in keys for t in range(-k,0)]
    if job['initialization_variant']=='baseline':return out
    budget=3*len(job['anchor_cs'])*k
    if len(out)>budget:raise ValueError('Initial seed budget exceeded')
    maximum=[key for key in keys if key.startswith('c48_')]
    if not maximum:raise ValueError('A qualified maximum-R safety anchor is required')
    counts={key:k for key in keys};j=0
    while len(out)<budget:
        key=maximum[j%len(maximum)];counts[key]+=1
        out.append((key,-counts[key]));j+=1
    if len(set(out))!=len(out):raise ValueError('Duplicate initialization evidence')
    return out


class OnlineView(OriginalView):
    def guard(self,thresholds):
        if list(thresholds)!=self.job['thresholds']:raise ValueError('Changed QoS target')
        result=variant_guard(self.guard_samples,self.job)
        self.qualification_queries=result['qualification_queries']
        return result

    def initial_samples(self,context,guard):
        return [self.get(context,key,t,self.job['seed'],'confirm') for key,t in warmup_schedule(guard,self.job)]

    def get(self,context,key,index,run,role,pilot_n=0):
        if role!='confirm':raise ValueError('Only current confirmation images enter the GP')
        tag=self.pair+[role,int(index)] # shared across methods AND initialization variants
        sample=self.backend.measure(context,key,role,self.roles[role],tag,
            meta=dict(method=self.job['method'],scenario=self.job['scenario'],replicate=self.job['replicate'],
                initialization_variant=self.job['initialization_variant'],logical_round=index+1,
                purpose='seed_warmup' if index<0 else 'online_control'))
        sample.pop('cqi',None);sample['telemetry']=None
        if index>=0:
            self.query_records[index+1]={k:sample[k] for k in ('randomness_seed','randomness_key','neural_forward_calls','neural_images','measurement_wall_seconds')}
        if index>=0 and (index==0 or (index+1)%self.backend.args.log_every==0):
            print('V903_ONLINE_QUERY',dict(variant=self.job['initialization_variant'],method=self.job['method'],
                scenario=self.job['scenario'],replicate=self.job['replicate'],round=index+1,
                action=key,psnr=float(sample['values'][:,0].mean()),accuracy=float(sample['values'][:,1].mean())),flush=True)
        return sample

    def audit(self,context,key,thresholds):
        self.audit_reads+=1
        panels=[self.backend.measure(context,key,'audit',self.roles['audit'],self.pair+['audit',d],
            meta=dict(method=self.job['method'],initialization_variant=self.job['initialization_variant'],purpose='final_audit'))
            for d in range(self.backend.args.audit_draws)]
        return certificate(average_samples(panels),thresholds,3.2)
