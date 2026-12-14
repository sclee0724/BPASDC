"""Read-only access to a fully enumerated frozen-neural measurement bank."""
import copy
import math
from pathlib import Path
import numpy as np
from lab_data import certificate,digest
from lab_gp import domain,paired_prior,cold_prior,interp
from v76_io import read,file_sha


def roles_for_ids(ids,seed=2026):
    """Partition original 5000 held-out images; never move training/test images."""
    if len(ids)!=5000 or len(set(ids))!=5000:raise ValueError('Expected 5000 distinct original held-out image IDs')
    order=np.random.default_rng(seed+770).permutation(len(ids)).tolist()
    sizes=[('prior',250),('calibration',250),('guard',750),('tune',1500),('confirm',1000),('audit',1250)]
    out={};start=0
    for key,n in sizes:out[key]=order[start:start+n];start+=n
    assert start==5000
    return out


def atomic_npz(path,**values):
    import os
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.npz.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())
    temp.replace(path)


class FreshBank:
    kind='fresh_neural_bank_replay'
    reference_scope='enumerated held-out replay grid, not continuous/global optimum; separate final audit cohort'
    supports_confirmation=True
    def __init__(self,path):
        self.path=Path(path);self.manifest=read(self.path/'manifest.json')
        if not self.manifest.get('complete'):raise ValueError('Measurement bank incomplete: finish --phase bank first')
        self.spec=self.manifest['spec'];self.sha256=digest(self.manifest)
        self.selected=self.spec['model_digest'];self.actions=domain();self.contexts=self.spec['contexts']
        self.n=1500;self.draws=self.spec['draws'];self.capacity=[self.draws]*len(self.actions)
        self.ids=self.spec['ids'];self.roles=self.spec['roles'];self._cache={};self._prior={};self._refs={}
        self.reads=[]
    def cell(self,context,key,draw):
        name=f'{context}/{key}/{draw:02d}.npz'
        if name not in self._cache:
            item=self.manifest['cells'][name];path=self.path/name
            if file_sha(path)!=item['sha256']:raise ValueError('Score bank checksum mismatch: '+name)
            with np.load(path,allow_pickle=False) as d:
                if str(d['fingerprint'].item())!=digest(self.spec):raise ValueError('Mixed score-bank provenance')
                v=np.c_[d['psnr'],d['correct']].astype(float);link=np.asarray(d['pilot_cqi'],float)
                if v.shape!=(len(self.ids),2) or link.shape!=(len(self.ids),):raise ValueError('Wrong score panel shape')
                self._cache[name]=(v,link)
        return self._cache[name]
    def sample(self,context,key,draw,role,n=None):
        indices=self.roles[role][:n] if n is not None else self.roles[role]
        if n is not None and n>len(self.roles[role]):raise ValueError('Image pool budget exceeded')
        v,cqi=self.cell(context,key,draw);timing=self.manifest['timing'][f'{context}/{key}']
        link=cqi[indices]
        return dict(action=key,ids=tuple(self.ids[i] for i in indices),values=v[indices],
            latency=timing['processing_ms'],latency_sem=timing['processing_sem_ms'],
            token=digest([self.sha256,context,key,draw,role,indices]),
            telemetry=np.array([link.mean(),link.std(ddof=1)]))
    def average(self,context,key,role,n=None):
        samples=[self.sample(context,key,i,role,n) for i in range(self.draws)]
        return dict(samples[0],values=np.mean([s['values'] for s in samples],0))
    def get(self,context,key,round_index,run=0,pool_n=None,role='tune'):
        if role not in ('tune','confirm'):raise ValueError('Policy cannot query calibration/audit roles')
        slot=int(digest([int(run),int(round_index)])[:12],16)%self.draws
        sample=self.sample(context,key,slot,role,pool_n)
        self.reads.append((context,key,role,sample['token']));return sample
    def guard(self,contexts,thresholds,beta):
        certs=[dict(context=c,**certificate(self.average(c,'c48_quality','guard'),thresholds,beta))
            for c in dict.fromkeys(contexts)]
        passed=all(c['passed'] for c in certs)
        initial=[f'c48_{m}' for m in ('quality','balanced','slim')
            if certificate(self.average(contexts[0],f'c48_{m}','guard'),thresholds,beta)['passed']]
        return dict(passed=passed,key='c48_quality',keys=['c48_quality'] if passed else [],initial_keys=initial,
            certificates=certs,scope='predeclared stress-envelope robust seed on disjoint 750-image guard role')
    def prior(self,context,kind):
        if kind=='cold':return cold_prior(self.actions)
        cache=(context,kind)
        if cache not in self._prior:
            panels={};checks={}
            for mode in ('slim','balanced','quality'):
                cs=[6,12,24,36,48];s=[self.average(context,f'c{c}_{mode}','prior') for c in cs]
                panels[mode]=dict(cs=cs,ids=s[0]['ids'],values=np.stack([v['values'] for v in s],1),
                    latency=[v['latency'] for v in s],latency_sem=[v['latency_sem'] for v in s])
                checks[mode]={c:self.average(context,f'c{c}_{mode}','calibration') for c in (8,16,28,40)}
            prior=paired_prior(self.actions,panels,checks)
            if kind=='legacy':
                # Conservative old-style, unmatched-cohort residual baseline.
                # The archive mode loads the original V76 fitted prior exactly;
                # fresh mode refits this declared approximation on new role IDs.
                mean=np.asarray(prior['mean']);scale=np.asarray(prior['residual_scale'])
                for i,a in enumerate(self.actions):
                    mode=a['mode'];p=panels[mode];w=interp(p['cs'],a['c'])
                    m=np.r_[p['values'].mean(0).T@w,np.asarray(p['latency'])@w]
                    errors=[];offsets=[]
                    for c,s in checks[mode].items():
                        pred=p['values'].mean(0).T@interp(p['cs'],c)
                        err=s['values'].mean(0)-pred
                        se=s['values'].std(0,ddof=1)/math.sqrt(len(s['ids']))
                        errors.append(np.abs(err)+1.645*se);offsets.append(np.minimum(err,0))
                    cs=list(checks[mode]);extra=np.array(errors)/3.2
                    mean[i]=m;mean[i,:2]+=[np.interp(a['c'],cs,np.array(offsets)[:,j]) for j in (0,1)]
                    scale[i,:2]=np.sqrt(np.maximum(scale[i,:2],[.25,.015])**2+
                        np.array([np.interp(a['c'],cs,extra[:,j]) for j in (0,1)])**2)
                prior.update(mean=mean.tolist(),residual_scale=scale.tolist(),fit_scope='fresh unmatched-cohort V76-style reference')
            self._prior[cache]=prior
        return copy.deepcopy(self._prior[cache])
    def reference(self,context,thresholds,pool_n=None,role='tune',beta=3.2):
        cache=(context,tuple(thresholds),pool_n,role,beta)
        if cache not in self._refs:
            values=[]
            for a in self.actions:
                s=self.average(context,a['key'],role,pool_n);m=s['values'].mean(0)
                good=m[0]>=thresholds[0] and m[1]>=thresholds[1] and s['latency']<=thresholds[2]
                values.append(dict(action=a['key'],r=a['c']/96,mean_feasible=bool(good),
                    certificate_feasible=certificate(s,thresholds,beta)['passed']))
            good=[r['r'] for r in values if r['mean_feasible']];cg=[r['r'] for r in values if r['certificate_feasible']]
            self._refs[cache]=dict(r_star=min(good) if good else None,certified_r_star=min(cg) if cg else None,
                scope=self.reference_scope,actions=values)
        return self._refs[cache]
    def audit(self,context,key,thresholds,beta):
        if key is None:return dict(available=False,reason='no incumbent')
        s=self.average(context,key,'audit')
        return dict(available=True,role='audit',certificate=certificate(s,thresholds,beta),
            current_phase_disjoint=True,previous_research_exposure_possible=True)
