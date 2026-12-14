"""Read-only contextual views; retain every original NPZ fingerprint/checksum."""
import copy
from pathlib import Path
import numpy as np
from lab_bank import FreshBank
from lab_data import digest
from v76_io import read,write,file_sha
from v80_bank import BankView,SyntheticRawBank


class CompositeBank:
    kind='composite_frozen_neural_bank_replay'
    def __init__(self,path):
        self.path=Path(path).resolve();self.manifest=read(self.path/'manifest.json')
        m=self.manifest
        if m.get('type')!='v88-read-only-context-view' or not m.get('complete'):raise ValueError('Incomplete contextual bank view')
        self.parts={}
        for item in m['components']:
            p=Path(item['path'])
            if not p.is_absolute():raise ValueError('Composite components require explicit absolute paths')
            if file_sha(p/'manifest.json')!=item['manifest_sha256']:raise ValueError('Component manifest changed: '+str(p))
            self.parts[item['id']]=FreshBank(p)
        self.spec=m['spec'];self.selected=self.spec['model_digest'];self.ids=self.spec['ids'];self.roles=self.spec['roles']
        self.draws=self.spec['draws'];self.contexts=self.spec['contexts'];self.sha256=digest(m)
        self.actions=next(iter(self.parts.values())).actions
        for b in self.parts.values():
            for k in ('model_digest','classifier','ids','roles','draws','precision','batch_size','semantic_refinement_enabled'):
                if b.spec[k]!=self.spec[k]:raise ValueError('Incompatible physical bank component: '+k)
        if set(m['routes'])!=set(self.contexts):raise ValueError('Context route mismatch')
        for context,ident in m['routes'].items():
            if ident not in self.parts or context not in self.parts[ident].contexts:raise ValueError('Missing routed context')
    def cell(self,context,key,draw):return self.parts[self.manifest['routes'][context]].cell(context,key,draw)
    def prior(self,context,kind):return self.parts[self.manifest['routes'][context]].prior(context,kind)


def load_bank(path):
    path=Path(path)
    return CompositeBank(path) if read(path/'manifest.json').get('type')=='v88-read-only-context-view' else FreshBank(path)


def context_view(paths,contexts,target):
    paths=[Path(p).resolve() for p in paths];target=Path(target).resolve()
    banks=[FreshBank(p) for p in paths];base=banks[0]
    routes={};used={}
    for context in contexts:
        available=[i for i,b in enumerate(banks) if context in b.contexts]
        if not available:raise ValueError('Missing actual measured context: '+context)
        i=available[0];routes[context]=str(i);used[str(i)]=(paths[i],banks[i])
    # Reuse the original bank directly when possible, keeping the V87 identity.
    if len(used)==1:return next(iter(used.values()))[0]
    spec=copy.deepcopy(base.spec);spec.update(version='88-read-only-context-view-1',contexts=list(contexts))
    spec['hardware']=dict(kind='per-context original timing hardware',
        contexts={context:used[ident][1].spec.get('hardware') for context,ident in routes.items()})
    timing={}
    for context,ident in routes.items():
        b=used[ident][1]
        for action in b.actions:
            key=f'{context}/{action["key"]}';timing[key]=b.manifest['timing'][key]
    value=dict(type='v88-read-only-context-view',complete=True,spec=spec,routes=routes,timing=timing,
        components=[dict(id=i,path=str(p),manifest_sha256=file_sha(p/'manifest.json')) for i,(p,b) in sorted(used.items())],
        note='Each source reader validates its own untouched NPZ fingerprint and SHA. Context-specific timing hardware remains in source manifests.')
    for p,b in used.values():
        for k in ('model_digest','classifier','ids','roles','draws','precision','batch_size','semantic_refinement_enabled'):
            if b.spec[k]!=spec[k]:raise ValueError('Refuse to combine different weights/data/precision: '+k)
    target.mkdir(parents=True,exist_ok=True)
    existing=target/'manifest.json'
    if existing.exists() and read(existing)!=value:raise ValueError('Context view changed; use a new output')
    write(value,existing);CompositeBank(target)
    return target


class AnalyticStressBank(SyntheticRawBank):
    """SNR-dependent engineering fixture only, never a neural substitute."""
    kind='analytic_v88_stress_only'
    def __init__(self,snr):
        super().__init__(snr);self.snr=snr;self._stress={}
        self.sha256=digest(['explicit-v88-SNR-stress',snr,self.draws,file_sha(Path(__file__))])
    def cell(self,context,key,draw):
        cache=(context,key,draw)
        if cache not in self._stress:
            value,cqi=super().cell(context,key,draw);v=value.copy();ray=context.startswith('rayleigh')
            deficit=20-self.snr;c=int(key.split('_')[0][1:]);mode=key.split('_')[1]
            v[:,0]-=.18*deficit+.10*deficit*ray
            rng=np.random.default_rng(80000+draw);rng.normal(size=5000);u=rng.random(5000)
            p=.72+.0033*c-.028*ray-.005*{'slim':1.,'balanced':.35,'quality':0.}[mode]-.0015*deficit-.0015*deficit*ray
            v[:,1]=(u<np.clip(p,.01,.99)).astype(float)
            self._stress[cache]=(v,cqi-deficit)
        return self._stress[cache]


def synthetic_view(snr):return BankView(AnalyticStressBank(snr),snr)
