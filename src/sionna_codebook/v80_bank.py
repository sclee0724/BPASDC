"""Views of the unchanged bank, disjoint development folds, exact CQI identity."""
import math
import numpy as np
from lab_gp import domain
from lab_data import certificate, digest
from v80_common import pair_for_snr, channel_context


class BankView:
    def __init__(self, bank, nominal_snr):
        self.bank = bank; self.contexts = list(pair_for_snr(nominal_snr))
        missing = set(self.contexts) - set(bank.contexts)
        if missing:
            raise ValueError('Missing measured contexts: '+','.join(sorted(missing))+
                             '. Explicitly run --phase measure at this same --snr; no SNR substitution.')
        self.actions = bank.actions; self.draws = bank.draws; self.capacity = [self.draws]*len(self.actions)
        self.sha256 = bank.sha256; self.selected = bank.selected; self.kind = bank.kind
        self.ids = bank.ids; self.roles = {k:list(v) for k,v in bank.roles.items()}
        order = np.random.default_rng(80026).permutation(self.roles['tune']).tolist()
        self.roles['dev_fit'] = order[:750]; self.roles['dev_check'] = order[750:1500]
        if len(self.roles['dev_fit']) != 750 or len(self.roles['dev_check']) != 750:
            raise ValueError('Expected 1500 unique development images')
        partition = [self.roles[k] for k in ('prior','calibration','guard','dev_fit','dev_check','confirm','audit')]
        flat = [i for role in partition for i in role]
        if len(self.ids) != 5000 or sorted(flat) != list(range(5000)) or len(flat) != len(set(flat)):
            raise ValueError('All seven image roles must form a disjoint 5000-image partition')
        self._references = {}; self.audit_reads = 0

    def prior(self, context, kind):
        return self.bank.prior(context, kind)

    def get(self, context, key, index, run, role, pilot_n=0):
        if role not in ('dev_fit','dev_check','confirm'):
            raise ValueError('Policy observations cannot read prior/calibration/guard/audit roles')
        draw = int(digest([int(run),int(index)])[:12],16) % self.draws
        sample = self.sample(context,key,draw,role)
        indices = self.roles[role]
        _, cqi = self.bank.cell(context,key,draw)
        selected = np.arange(len(indices))
        if pilot_n:
            if pilot_n < 2 or pilot_n > len(indices): raise ValueError('Invalid observed packet CQI count')
            rng = np.random.default_rng(int(digest(['v80-subset',role,int(run),int(index)])[:12],16))
            selected = np.sort(rng.choice(len(indices),pilot_n,replace=False))
        observed = np.asarray(cqi)[np.asarray(indices)[selected]].astype('<f8')
        observed_ids = [self.ids[indices[i]] for i in selected]
        sample.update(telemetry=np.array([observed.mean(),observed.std(ddof=1)]),
                      pilot_images_observed=len(selected),
                      pilot_evidence_token=digest([observed_ids,observed.tolist()]))
        # Evidence identity excludes true context/action/draw labels. For 16/4
        # CQIs it includes the exact packet subset, not the full QoS-panel token.
        return sample

    def sample(self, context, key, draw, role):
        indices = self.roles[role]
        values,cqi = self.bank.cell(context,key,draw)
        timing = self.bank.manifest['timing'][f'{context}/{key}']
        return dict(action=key,ids=tuple(self.ids[i] for i in indices),values=values[indices],
                    latency=timing['processing_ms'],latency_sem=timing['processing_sem_ms'],
                    token=digest([self.sha256,context,key,int(draw),role,indices]))

    def average(self, context, key, role):
        ss = [self.sample(context,key,d,role) for d in range(self.draws)]
        return dict(ss[0],values=np.mean([s['values'] for s in ss],0))

    def guard(self, thresholds):
        certificates = {}; keys=[]
        for mode in ('quality','balanced','slim'):
            key = 'c48_'+mode
            cc = [dict(context=c,**certificate(self.average(c,key,'guard'),thresholds,3.2)) for c in self.contexts]
            certificates[key] = cc
            if all(c['passed'] for c in cc):keys.append(key)
        return dict(passed='c48_quality' in keys,key='c48_quality',keys=keys,
                    certificates=certificates,scope='offline prequalification over declared channel-type envelope; no future change time')

    def reference(self, context, thresholds, role):
        cache = (context,tuple(thresholds),role)
        if cache not in self._references:
            actions=[]
            for arm in self.actions:
                sample=self.average(context,arm['key'],role);cert=certificate(sample,thresholds,3.2)
                p,a=sample['values'].mean(0);d=sample['latency']
                actions.append(dict(action=arm['key'],r=arm['c']/96,certified=cert['passed'],
                                    feasible=bool(p>=thresholds[0] and a>=thresholds[1] and d<=thresholds[2])))
            eligible=[v['r'] for v in actions if v['certified']]
            self._references[cache]=dict(r_star=min(eligible) if eligible else None,
                actions={v['action']:v for v in actions},scope='posthoc finite-grid reference; never policy input')
        return self._references[cache]

    def audit(self, context, key, thresholds):
        self.audit_reads += 1
        return certificate(self.average(context,key,'audit'),thresholds,3.2)

    def pilot_features(self):
        out={}
        for context in self.contexts:
            panels=np.asarray([self.bank.cell(context,'c48_quality',d)[1][self.roles['calibration']]
                               for d in range(self.draws)])
            out[context]=np.array([panels.mean(),panels.std(axis=1,ddof=1).mean()])
        return out


class SyntheticRawBank:
    """Explicitly labelled analytic fixture; never a silent real-bank fallback."""
    kind='synthetic_stress_only'
    def __init__(self,snr=20.,draws=3):
        from lab_bank import roles_for_ids
        self.contexts=list(pair_for_snr(snr));self.ids=[f'synthetic:{i}' for i in range(5000)]
        self.roles=roles_for_ids(self.ids);self.draws=draws;self.actions=domain();self._cache={}
        self.sha256=digest(['v80 synthetic',snr,draws]);self.selected='synthetic-random-fixture-only'
        self.manifest={'timing':{f'{c}/{a["key"]}':dict(processing_ms=8.+{'slim':0.,'balanced':1.,'quality':2.}[a['mode']],
                       processing_sem_ms=.02) for c in self.contexts for a in self.actions}}
    def cell(self,context,key,draw):
        index=(context,key,draw)
        if index not in self._cache:
            c=int(key.split('_')[0][1:]);mode=key.split('_')[1];ray=channel_context(context)[0]=='rayleigh'
            rng=np.random.default_rng(80000+draw)
            difficulty=rng.normal(size=5000);u=rng.random(5000)
            mode_loss={'slim':1.,'balanced':.35,'quality':0.}[mode]
            psnr=29.+.27*c-2.5*ray-mode_loss+.7*difficulty
            p=np.clip(.72+.0033*c-.028*ray-.005*mode_loss,.01,.99)
            values=np.c_[psnr,(u<p).astype(float)]
            prng=np.random.default_rng(81000+draw)
            cqi=(17.5 if ray else 20.)+(5.5 if ray else 1.4)*prng.normal(size=5000)
            self._cache[index]=(values,cqi)
        return self._cache[index]
    def prior(self,context,kind):
        from lab_gp import cold_prior
        if kind=='cold':return cold_prior(self.actions)
        means=np.array([self.cell(context,a['key'],0)[0][self.roles['prior']].mean(0) for a in self.actions])
        return dict(keys=[a['key'] for a in self.actions],
            mean=np.c_[means,np.repeat(9.,len(means))].tolist(),
            mean_covariance=np.zeros((3,len(means),len(means))).tolist(),
            residual_scale=np.tile([.6,.025,.15],(len(means),1)).tolist())
