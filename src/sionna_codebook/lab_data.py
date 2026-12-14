"""Measured-score sources. A missing neural measurement is never synthesized."""
import copy
import hashlib
import json
import math
from pathlib import Path
import zipfile
import numpy as np
from lab_gp import action,domain,paired_prior,legacy_prior,restrict_prior,cold_prior


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def sample_from_measurement(key,m,token):
    v=m['image_statistics']
    return dict(action=key,ids=tuple(v['ids']),values=np.c_[v['psnr'],v['accuracy']].astype(float),
        latency=float(m['mean'][2]),latency_sem=float(m['sem'][2]),token=token,telemetry=None)


def certificate(sample,thresholds,beta,*,accuracy_beta=None,psnr_beta=None):
    values=np.asarray(sample['values']);n=len(values);mu=values.mean(0)
    sem=values.std(0,ddof=1)/math.sqrt(n)
    sem[1]=max(sem[1],math.sqrt(max(1e-8,mu[1]*(1-mu[1]))/n),.5/n)
    lo=mu-beta*sem;hi=sample['latency']+beta*sample['latency_sem']
    if psnr_beta is not None:
        lo[0] = mu[0] - psnr_beta * sem[0]
    if accuracy_beta is not None:
        lo[1] = mu[1] - accuracy_beta * sem[1]
    result = dict(passed=bool(lo[0]>=thresholds[0] and lo[1]>=thresholds[1] and hi<=thresholds[2]),
        mean=[float(mu[0]),float(mu[1]),sample['latency']],lower=[float(lo[0]),float(lo[1])],
        latency_upper=hi,n=n,beta=beta,method='unique-image normal approximation; not a distribution-free bound')
    if accuracy_beta is not None:
        result['accuracy_beta'] = accuracy_beta
    if psnr_beta is not None:
        result['psnr_beta'] = psnr_beta
    return result


class ArchiveBank:
    kind='actual_neural_archive_replay'
    has_pilots=False
    reference_scope='restricted cached online-cohort mean grid; not independent or global optimum'
    supports_confirmation=False
    def __init__(self,path):
        self.path=Path(path);self.cells={};self.guards={};self.priors={};self.panels={};self.checks={}
        self.reads=[]
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:raise ValueError('Corrupt diagnostics ZIP')
            settings=json.loads(z.read('settings.json'));self.model=settings.get('source',{})
            self.selected=json.loads(z.read('transceiver/selection.json'))['selected_model_digest']
            for name in z.namelist():
                if name.startswith('safe_bo/') and name.endswith('/episode_state.json'):
                    state=json.loads(z.read(name))
                    for obs in state['observations']:
                        m=obs['measurement'];meta=m['provenance'];context=f"{meta['channel']}{meta['snr_db']:g}"
                        if meta['model_digest']!=self.selected:raise ValueError('Mixed neural models')
                        token=digest([context,obs['action'],obs['measurement_seed'],meta['source_cohort']])
                        group=self.cells.setdefault((context,obs['action']),{})
                        group.setdefault(token,sample_from_measurement(obs['action'],m,token))
                if name.startswith('safe_bo/') and name.endswith('/summary.json'):
                    summary=json.loads(z.read(name));context=f"awgn{summary['snr_db']:g}"
                    for check in summary['certification']['checks']:
                        if check['action']=='c48_quality':
                            m=check['measurement'];token=digest([context,check['action'],m['provenance']])
                            self.guards.setdefault(context,{})[token]=sample_from_measurement(check['action'],m,token)
            contexts=sorted({c for c,k in self.cells})
            for context in contexts:
                prefix='safe_bo/awgn_snr'+context.replace('awgn','')+'/'
                cal=json.loads(z.read(prefix+'calibration.json'))
                self.priors[context]=legacy_prior(cal)
                raw=json.loads(z.read(prefix+'calibration_progress.json'))['raw']
                panels={};checks={}
                for mode in ('slim','balanced','quality'):
                    keys=sorted((k for k in raw if k.startswith('prior:') and k.endswith('_'+mode)),key=lambda k:int(k.split(':c')[1].split('_')[0]))
                    rows=[sample_from_measurement(k.split(':')[1],raw[k],k) for k in keys]
                    panels[mode]=dict(cs=[action(k.split(':')[1])['c'] for k in keys],
                        ids=rows[0]['ids'],values=np.stack([r['values'] for r in rows],1),
                        latency=[r['latency'] for r in rows],latency_sem=[r['latency_sem'] for r in rows])
                    checks[mode]={action(k.split(':')[1])['c']:sample_from_measurement(k.split(':')[1],m,k)
                        for k,m in raw.items() if k.startswith('bias:') and k.endswith('_'+mode)}
                self.panels[context],self.checks[context]=panels,checks
        self.cells={k:list(v.values()) for k,v in self.cells.items()}
        self.contexts=contexts
        common=set.intersection(*({k for c,k in self.cells if c==context} for context in contexts))
        self.actions=[a for a in domain() if a['key'] in common]
        self.capacity=[min(len(self.cells[(context,a['key'])]) for context in contexts) for a in self.actions]
        self.n=len(next(iter(self.cells.values()))[0]['ids'])
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self._prior_cache={};self._ref_cache={}

    def prior(self,context,kind):
        if kind=='cold':return cold_prior(self.actions)
        key=(context,kind)
        if key not in self._prior_cache:
            p=self.priors[context] if kind=='legacy' else paired_prior(domain(),self.panels[context],self.checks[context])
            self._prior_cache[key]=restrict_prior(p,[a['key'] for a in self.actions])
        return copy.deepcopy(self._prior_cache[key])

    def get(self,context,key,round_index,run=0,pool_n=None,role='tune'):
        if role!='tune':raise KeyError('Archive has no separate confirmation query pool')
        records=self.cells.get((context,key))
        if not records:raise KeyError('Missing actual neural measurement: '+context+'/'+key)
        slot=int(digest([int(run),int(round_index)])[:12],16)%len(records)
        source=records[slot]
        n=pool_n or self.n
        if n>self.n:raise ValueError('Cannot invent additional images from a 750-image archive')
        self.reads.append((context,key,source['token']))
        out=dict(source,ids=source['ids'][:n],values=source['values'][:n])
        out['token']=digest([source['token'],n])
        return out

    def guard(self,contexts,thresholds,beta):
        records=[];certs=[]
        for context in dict.fromkeys(contexts):
            rows=list(self.guards.get(context,{}).values())
            if not rows:return dict(passed=False,key='c48_quality',reason='guard_measurement_unavailable')
            if any(r['ids']!=rows[0]['ids'] for r in rows):raise ValueError('Guard images differ')
            average=dict(rows[0],values=np.mean([r['values'] for r in rows],0),
                latency=float(np.mean([r['latency'] for r in rows])))
            cert=certificate(average,thresholds,beta);certs.append(dict(context=context,**cert))
        robust=['c48_quality'] if all(c['passed'] for c in certs) else []
        initial=[]
        for mode in ('quality','balanced','slim'):
            key='c48_'+mode;rows=self.cells.get((contexts[0],key),[])
            if rows:
                average=dict(rows[0],values=np.mean([r['values'] for r in rows],0))
                if certificate(average,thresholds,beta)['passed']:initial.append(key)
        return dict(passed=bool(robust),key='c48_quality',keys=robust,initial_keys=initial or robust,certificates=certs,
            scope='prequalified robust guard on stored 2250-image certification cohort')

    def reference(self,context,thresholds,pool_n=None,role='tune',beta=3.2):
        key=(context,tuple(thresholds),pool_n,role,beta)
        if key in self._ref_cache:return self._ref_cache[key]
        values=[]
        n=pool_n or self.n
        for a in self.actions:
            records=self.cells[(context,a['key'])]
            sample=dict(records[0],values=np.mean([r['values'][:n] for r in records],0),ids=records[0]['ids'][:n],
                latency=float(np.mean([r['latency'] for r in records])))
            mu=sample['values'].mean(0)
            feasible=mu[0]>=thresholds[0] and mu[1]>=thresholds[1] and sample['latency']<=thresholds[2]
            values.append(dict(action=a['key'],r=a['c']/96,mean_feasible=bool(feasible),
                certificate_feasible=certificate(sample,thresholds,beta)['passed']))
        good=[r['r'] for r in values if r['mean_feasible']]
        certified=[r['r'] for r in values if r['certificate_feasible']]
        result=dict(r_star=min(good) if good else None,certified_r_star=min(certified) if certified else None,
            scope=self.reference_scope,actions=values)
        self._ref_cache[key]=result
        return result

    def audit(self,context,key,thresholds,beta):
        # Only return an independent-cohort result if it actually exists.
        # The archive has sparse final certificate records, not a full audit grid.
        return dict(available=False,reason='full independent audit grid not stored in V76 archive')


class SyntheticBank:
    kind='synthetic_stress_only'
    reference_scope='known synthetic finite grid; not CIFAR performance'
    supports_confirmation=True
    def __init__(self,n=200,step=2):
        self.actions=[action(f'c{c}_{m}') for m in ('slim','balanced','quality') for c in list(range(6,49,step))]
        self.contexts=['awgn20','awgn10','rayleigh20'];self.n=n;self.reads=[];self._prior_cache={};self._refs={}
        self.capacity=[5]*len(self.actions)

    def mean(self,context,key):
        a=action(key);c=a['c'];q={'slim':-.008,'balanced':-.003,'quality':0}[a['mode']]
        shift={'awgn20':0.,'awgn10':1.,'rayleigh20':1.5}[context]
        return np.array([29+.25*c-2.2*shift,.715+.0035*c-.035*shift+q,10.+(a['mode']!='quality')])

    def prior(self,context,kind):
        if kind=='cold':return cold_prior(self.actions)
        n=len(self.actions);means=[self.mean(context,a['key']).tolist() for a in self.actions]
        return dict(keys=[a['key'] for a in self.actions],mean=means,
            mean_covariance=np.zeros((3,n,n)).tolist(),residual_scale=np.tile([.35,.015,.10],(n,1)).tolist())

    def get(self,context,key,round_index,run=0,pool_n=None,role='tune'):
        n=pool_n or self.n
        if n>self.n:raise ValueError('Synthetic pool budget exceeded')
        role_seed=0 if role=='tune' else 100000
        draw=int(digest([int(run),int(round_index)])[:12],16)%5
        rng=np.random.default_rng(role_seed+draw+1234)
        difficulty=rng.normal(0,1,n)
        mu=self.mean(context,key)
        # Fractional image correctness models averaged draws; synthetic only.
        values=np.c_[mu[0]+.6*difficulty,np.clip(mu[1]+.04*difficulty,0,1)]
        self.reads.append((context,key,draw))
        return dict(action=key,ids=tuple(role+':'+str(i) for i in range(n)),values=values,
            latency=float(mu[2]),latency_sem=.02,token=digest([context,key,draw,role,n]),
            telemetry=np.array([20-6*{'awgn20':0,'awgn10':1,'rayleigh20':1.5}[context],
                1+3*(context=='rayleigh20')])+rng.normal(0,.03,2))

    def guard(self,contexts,thresholds,beta):
        certs=[certificate(self.get(c,'c48_quality',0),thresholds,beta) for c in set(contexts)]
        return dict(passed=all(c['passed'] for c in certs),key='c48_quality',keys=['c48_quality'],
            initial_keys=['c48_quality','c48_balanced','c48_slim'],certificates=certs,scope='synthetic guard')

    def reference(self,context,thresholds,pool_n=None,role='tune',beta=3.2):
        cache=(context,tuple(thresholds),pool_n,role,beta)
        if cache in self._refs:return self._refs[cache]
        result=[]
        for a in self.actions:
            m=self.mean(context,a['key']);p,acc,t=thresholds
            n=pool_n or self.n
            # Analytic synthetic reference, never a hidden neural query.
            sem=np.array([.6/math.sqrt(n),max(.04/math.sqrt(n),math.sqrt(m[1]*(1-m[1])/n))])
            lower=m[:2]-beta*sem
            result.append(dict(action=a['key'],r=a['c']/96,mean_feasible=bool(m[0]>=p and m[1]>=acc and m[2]<=t),
                certificate_feasible=bool(lower[0]>=p and lower[1]>=acc and m[2]+beta*.02<=t)))
        good=[r['r'] for r in result if r['mean_feasible']]
        cg=[r['r'] for r in result if r['certificate_feasible']]
        self._refs[cache]=dict(r_star=min(good) if good else None,certified_r_star=min(cg) if cg else None,actions=result,scope=self.reference_scope)
        return self._refs[cache]

    def audit(self,context,key,thresholds,beta):
        cert=certificate(self.get(context,key,10,role='confirm'),thresholds,beta)
        return dict(available=True,certificate=cert,synthetic=True)
