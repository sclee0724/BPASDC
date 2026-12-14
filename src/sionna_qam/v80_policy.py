"""Two explicit safe-search constructions. No true online channel labels."""
import numpy as np
from lab_gp import GP,Store,snapshot,select
from v80_common import gp_profile


def bounds(gp,store,thresholds,n,guard,candidate,expansion=True,beta=3.2):
    accuracy_beta = candidate.get('operating_accuracy_beta') if beta == 3.2 else None
    psnr_beta = candidate.get('operating_psnr_beta') if beta == 3.2 else None
    result=snapshot(gp,store,thresholds,beta,n,guard['key'],guard['passed'],
                    expansion=expansion and candidate['acquisition']!='lipschitz',guard_keys=guard['keys'],
                    accuracy_beta=accuracy_beta,psnr_beta=psnr_beta)
    if candidate['acquisition']!='lipschitz':return result
    p,a,d=thresholds
    lower=np.minimum.reduce([(d-result['upper'][:,2])/.3,
                              (result['lower'][:,1]-a)/.02,(result['lower'][:,0]-p)/.5])
    upper=np.minimum.reduce([(d-result['lower'][:,2])/.3,
                              (result['upper'][:,1]-a)/.02,(result['upper'][:,0]-p)/.5])
    r=result['rates'];modes=np.array([v['mode'] for v in gp.actions])
    distance=np.abs(r[:,None]-r[None,:])*candidate['lipschitz']
    distance=np.where(modes[:,None]==modes[None,:],distance,np.inf)
    safe=result['safe'].copy()
    while True:
        certified=(lower[:,None]-distance>=0)&safe[:,None]
        new=safe|certified.any(0)
        if np.array_equal(new,safe):break
        safe=new
    inc=int(min(np.flatnonzero(safe),key=lambda i:(r[i],result['mean'][i,2],gp.keys[i]))) if safe.any() else None
    minimizers=safe&(r<=r[inc]+1e-12) if inc is not None else safe.copy()
    gain=((upper[:,None]-distance>=0)&~safe[None,:]).sum(1)
    expanders=safe&(gain>0) if expansion else np.zeros_like(safe)
    result.update(safe=safe,incumbent=inc,minimizers=minimizers,expanders=expanders,gain=gain,
                  score=upper-lower,safety_lower=lower,safety_upper=upper)
    return result


class Controller:
    """Decision API contains only fixed development settings and past feedback."""
    def __init__(self,actions,prior,candidate,thresholds,n,guard,method,watchdog,phase_budget,detector=None,capacity=3):
        if method not in ('no_reset','declared_reset','detected_reset'):raise ValueError(method)
        if watchdog not in (0,2):raise ValueError('Watchdog ablation must be 0 or 2 rounds')
        self.actions=actions;self.prior=prior;self.candidate=candidate;self.thresholds=thresholds
        self.n=n;self.guard=guard;self.method=method;self.watchdog_budget=watchdog
        self.phase_budget=phase_budget;self.detector=detector
        self.capacity=capacity
        self.gp=GP(actions,prior,gp_profile(candidate));self.store=Store()
        self.pending=False;self.watchdog=0;self.reanchor=0;self.last_reset=0;self.resets=[]
        self.last_reset_applied=False
    def seed(self,samples):
        for sample in samples:self.store.add(sample)
        if self.detector:self.detector.initialize(samples)
    def decide(self,t):
        self.last_reset_applied=False
        if self.pending:
            self.gp=GP(self.actions,self.prior,gp_profile(self.candidate));self.store=Store()
            self.pending=False;self.last_reset=t;self.reanchor=3;self.watchdog=0
            self.resets.append(t+1);self.last_reset_applied=True
        explore=self.candidate['acquisition']=='lipschitz' or (
            t-self.last_reset<int(self.phase_budget*self.candidate['explore_fraction']) or t%5==0)
        snap=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=explore)
        if self.reanchor:
            key=self.guard['key'];reason='three_round_reanchor';self.reanchor-=1
        elif self.watchdog:
            key=self.guard['key'];reason='violation_watchdog';self.watchdog-=1
        else:
            ix,reason=select(snap,self.store,self.capacity,explore=explore,capacity=[self.capacity]*len(self.actions))
            if ix is None:raise RuntimeError('No conditional safe action despite prequalified guard')
            key=snap['keys'][ix]
        return key,reason,snap
    def observe(self,sample,t,declared_change=False):
        mean=np.r_[sample['values'].mean(0),sample['latency']]
        p,a,d=self.thresholds;bad=[bool(mean[0]<p),bool(mean[1]<a),bool(mean[2]>d)]
        event=self.detector.update(sample,t) if self.detector else dict(alarm=False,new_pilot_evidence=False,
            cusum=0.,pilot_z=0.,alarm_source=None,detector_state='not_enabled')
        if self.method=='declared_reset' and declared_change:self.pending=True
        if self.method=='detected_reset' and event['alarm']:self.pending=True
        if any(bad):self.watchdog=max(self.watchdog,self.watchdog_budget)
        fresh=self.store.add(sample)
        after=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=False)
        return mean,bad,event,fresh,after
    def proposal(self):
        result=bounds(self.gp,self.store,self.thresholds,self.n,self.guard,self.candidate,expansion=False,beta=3.8)
        # Final proposals use direct GP bounds, not unvalidated propagated-only
        # certificates. Audit failure means abstention, never another search.
        safe=result['gp_safe'].copy()
        for key in self.guard['keys']:safe[result['keys'].index(key)]=True
        i=min(np.flatnonzero(safe),key=lambda i:(result['rates'][i],result['mean'][i,2],result['keys'][i])) if safe.any() else None
        return dict(action=None,r=None,beta=3.8) if i is None else dict(action=result['keys'][i],r=float(result['rates'][i]),beta=3.8)
