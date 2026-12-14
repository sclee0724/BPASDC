"""Width-specific rate trends, empirical anchor covariance, residual GPs.

Calibration measurements are never counted as online exploration. Bounds remain
empirical GP credible intervals; this module does not assert a SafeOpt theorem.
"""
import math
import numpy as np
from v7_gp import combine_images
from v73_control import JointWidthEpisode


def interpolation_weights(cs, c):
    cs=np.asarray(cs,dtype=float)
    if len(cs)<2 or np.any(np.diff(cs)<=0) or not cs[0]<=c<=cs[-1]:
        raise ValueError('Sorted anchors bracketing the action are required')
    weights=np.zeros(len(cs))
    if c==cs[-1]:weights[-1]=1.;return weights
    j=max(0,int(np.searchsorted(cs,c,side='right')-1))
    t=(c-cs[j])/(cs[j+1]-cs[j])
    weights[j]=1-t;weights[j+1]=t
    return weights


def fit_prior(actions, anchor_panels):
    """anchor_panels[mode] contains aligned image x anchor x (PSNR,accuracy).

    The covariance of anchor means uses actual paired images, rather than
    pretending that evaluations of one image at multiple rates are independent.
    """
    n=len(actions);means=np.zeros((n,3));cov=np.zeros((3,n,n));scales=np.zeros((n,3));checks=[]
    for mode, panel in anchor_panels.items():
        cs=panel['cs'];samples=np.asarray(panel['samples'],float)
        latency=np.asarray(panel['latency'],float);latency_sem=np.asarray(panel['latency_sem'],float)
        if samples.ndim!=3 or samples.shape[1:]!=(len(cs),2) or len(samples)<2:
            raise ValueError('Aligned per-image anchor scores are required')
        if not np.isfinite(samples).all() or not ((samples[:,:,1]>=0)&(samples[:,:,1]<=1)).all():
            raise ValueError('Invalid calibration scores')
        indices=[i for i,a in enumerate(actions) if a.mode==mode]
        weights=np.stack([interpolation_weights(cs,actions[i].c) for i in indices])
        anchor_means=np.c_[samples.mean(0),latency]
        means[indices]=weights@anchor_means
        # LOO interior-anchor errors retain interpolation bias and paired SEM.
        errors=[]
        for j in range(1,len(cs)-1):
            t=(cs[j]-cs[j-1])/(cs[j+1]-cs[j-1])
            residual=samples[:,j,:]-(1-t)*samples[:,j-1,:]-t*samples[:,j+1,:]
            bias=residual.mean(0);sem=residual.std(0,ddof=1)/math.sqrt(len(samples))
            errors.append(np.abs(bias)+2*sem)
            checks.append(dict(mode=mode,c=cs[j],bias=bias.tolist(),paired_sem=sem.tolist()))
        floor=np.array([.25,.015])
        amplitude=np.maximum(floor,np.max(errors,axis=0)) if errors else np.array([2.,.08])
        latency_error=max(.05,float(np.ptp(latency))*.5,float(np.median(latency_sem))*2)
        scales[indices]=np.r_[amplitude,latency_error]
        for metric in range(2):
            anchor_cov=np.atleast_2d(np.cov(samples[:,:,metric],rowvar=False,ddof=1))/len(samples)
            cov[metric][np.ix_(indices,indices)]=weights@anchor_cov@weights.T
        cov[2][np.ix_(indices,indices)]=weights@np.diag(latency_sem**2)@weights.T
    if np.any(scales<=0):raise ValueError('Every decoder mode needs calibration anchors')
    return dict(keys=[a.key for a in actions],mean=means.tolist(),mean_covariance=cov.tolist(),
        residual_scale=scales.tolist(),loo_checks=checks,
        prior_observations_are_online=False,canonical_test_used=False,
        model='independent decoder budgets; interpolated rate mean + residual Matern GP',
        covariance='paired-image covariance of anchor means; separate width blocks',
        validation_scope='interior-anchor cross-validation on prior cohort; final action certification is disjoint')


class TrendGP:
    def __init__(self,config,prior):
        if list(config.keys)!=prior['keys']:raise ValueError('Prior/action order mismatch')
        self.config=config;self.offset=np.asarray(prior['mean']);self.scale=np.asarray(prior['residual_scale'])
        x=np.array([a.c/max(v.c for v in config.actions) for a in config.actions])
        d=np.abs(x[:,None]-x[None,:])/config.length_scale[0]
        z=math.sqrt(5)*d;k=(1+z+z*z/3)*np.exp(-z)
        same=np.array([[a.mode==b.mode for b in config.actions] for a in config.actions])
        self.covariance=np.asarray(prior['mean_covariance']).copy()
        for metric in range(3):
            self.covariance[metric]+=k*same*np.outer(self.scale[:,metric],self.scale[:,metric])
        self.indices={key:i for i,key in enumerate(config.keys)}
        self.last_aggregated=[]

    def posterior(self,observations):
        groups={}
        for row in observations:groups.setdefault(row['action'],[]).append(row['measurement'])
        combined=[dict(action=key,measurement=combine_images(value)) for key,value in groups.items()]
        self.last_aggregated=combined
        mean=self.offset.copy();covariance=self.covariance.copy()
        if combined:
            indices=np.array([self.indices[r['action']] for r in combined])
            values=np.array([r['measurement']['mean'] for r in combined])
            errors=np.maximum(np.array([r['measurement']['sem'] for r in combined]),self.config.observation_sem_floor)
            for metric in range(3):
                base=self.covariance[metric];cross=base[:,indices]
                matrix=base[np.ix_(indices,indices)].copy()
                matrix.flat[::len(indices)+1]+=errors[:,metric]**2+1e-10
                chol=np.linalg.cholesky(matrix)
                alpha=np.linalg.solve(chol.T,np.linalg.solve(chol,values[:,metric]-self.offset[indices,metric]))
                mean[:,metric]+=cross@alpha
                projected=np.linalg.solve(chol,cross.T)
                covariance[metric]-=projected.T@projected
        variance=np.maximum(np.stack([np.diag(v) for v in covariance],axis=1),0.)
        return mean,variance,covariance


class TrendEpisode(JointWidthEpisode):
    def __init__(self,config,context,evaluator,output_dir,prior,population_floor,max_queries=4):
        import hashlib,json
        context=dict(context,prior_sha256=hashlib.sha256(json.dumps(prior,sort_keys=True).encode()).hexdigest(),
            decision_policy='neighbor-first measured empirical SafeOpt',
            declared_seed_candidates=[f'c48_{m}' for m in dict.fromkeys(a.mode for a in config.actions)])
        super().__init__(config,context,evaluator,output_dir,population_floor,max_queries)
        self.gp=TrendGP(config,prior)

    def certify_seed(self,validation_evaluator,stop_callback=None):
        # Every budget seed is an actual initial validation measurement. It is
        # recorded separately and never presented as a newly explored action.
        if self.state['status']!='needs_seed':return self.state['seed_action'] is not None
        for key in self.context['declared_seed_candidates']:
            attempts=[r for r in self.state['seed_attempts'] if r['action']==key]
            for repeat in range(len(attempts),self.config.seed_repeats):
                if self._stop(stop_callback,'needs_seed'):return False
                pending=self.state['seed_pending']
                if pending is None:
                    pending=dict(action=key,repeat=repeat,seed=int(self.rng.integers(1,2**31-1)))
                    self.state['seed_pending']=pending;self.save()
                if pending['action']!=key or pending['repeat']!=repeat:raise ValueError('Seed resume mismatch')
                measurement=self._measurement(validation_evaluator(key,pending['seed']))
                entry=dict(**pending,measurement=measurement);attempts.append(entry)
                self.state['seed_attempts'].append(entry);self.state['seed_pending']=None;self.save()
            aggregate=combine_images([r['measurement'] for r in attempts])
            sem=np.maximum(aggregate['sem'],self.population_floor)
            lower,upper=self._bounds(np.asarray(aggregate['mean']),sem**2,self.config.seed_confidence_sigma)
            certified=bool(self._safe(lower,upper))
            certs=self.state.setdefault('budget_seed_certificates',{})
            certs[key]=dict(passed=certified,lower=lower.tolist(),upper=upper.tolist(),
                           unique_images=aggregate['n'])
            # All actual seed measurements (including failed seeds) are valid
            # GP data; failed seeds never become a certified fallback.
            if not any(r['action']==key and r.get('source')=='seed_validation' for r in self.state['observations']):
                self.state['observations'].extend(dict(action=key,source='seed_validation',
                    measurement_seed=r['seed'],measurement=r['measurement']) for r in attempts)
            if certified and (self.state['seed_action'] is None or key=='c48_quality'):
                self.state['seed_action']=key
            self.save()
        self.state['status']='running' if self.state['seed_action'] is not None else 'seed_infeasible'
        self.save();return self.state['seed_action'] is not None

    def posterior_snapshot(self):
        snap=super().posterior_snapshot()
        variance=np.asarray(snap['gp_variance'])
        snap['normalized_width']=np.max(2*self.config.confidence_sigma*np.sqrt(variance)/
            np.maximum(self.gp.scale,self.population_floor[None,:]),axis=1).tolist()
        snap['algorithm']='width-specific trend + residual GP; neighbor-first empirical SafeOpt'
        return snap

    def decide(self):
        snap=self.posterior_snapshot();safe=np.asarray(snap['safe'])
        if not safe.any():return None,'no_gp_certified_safe_action',snap
        if self.state['recovery_required']:
            i=self.config.keys.index(self.state['seed_action'])
            return (i,'recover_at_verified_seed',snap) if safe[i] else (None,'recovery_seed_uncertified',snap)
        counts=np.array([sum(r['action']==key for r in self.state['rows']) for key in self.config.keys])
        observed={r['action'] for r in self.state['observations']}
        adjacent=[]
        for mode in dict.fromkeys(a.mode for a in self.config.actions):
            cs=[self.config.action_map[k].c for k in observed if self.config.action_map[k].mode==mode]
            if cs:
                key=f'c{min(cs)-1}_{mode}'
                if key in self.config.keys:
                    i=self.config.keys.index(key)
                    if safe[i] and key not in observed:adjacent.append(i)
        if adjacent:
            i=max(adjacent,key=lambda j:(snap['possible_expansions'][j],snap['normalized_width'][j],-snap['cost_lower'][j]))
            return int(i),'certified_adjacent_rate_query',snap
        unqueried=np.array([key not in observed for key in self.config.keys])
        candidates=np.flatnonzero(safe & unqueried)
        if len(candidates):
            i=max(candidates,key=lambda j:(snap['possible_expansions'][j],snap['normalized_width'][j],-snap['cost_lower'][j]))
            return int(i),'certified_new_budget_query',snap
        expanders=safe & np.asarray(snap['expanders'])
        candidates=np.flatnonzero(expanders & (counts<self.max_queries))
        if len(candidates):
            i=max(candidates,key=lambda j:snap['normalized_width'][j]/math.sqrt(1+counts[j]))
            return int(i),'measured_safe_expander',snap
        return None,'no_new_certified_action_or_informative_expander',snap

    def summary(self):
        result=super().summary()
        result.pop('nearest_lower_rate_candidate',None)
        result['budget_seed_certificates']=self.state.get('budget_seed_certificates',{})
        result['seed_attempts_are_online_expansion']=False
        result['seed_screening_claim']='validation commissioning may include infeasible candidates; not certified online deployment'
        result['seed_screening_mean_violation_measurements']=sum(
            r['measurement']['mean'][0]<self.config.thresholds[0] or
            r['measurement']['mean'][1]<self.config.thresholds[1] or
            r['measurement']['mean'][2]>self.config.thresholds[2]
            for r in self.state['seed_attempts'])
        result['gp_model']='independent width-specific rate trends and residual GPs'
        result['nearest_same_width_neighbors']={}
        if self.state['observations']:
            snap=self.posterior_snapshot()
            for mode in dict.fromkeys(a.mode for a in self.config.actions):
                cs=[a.c for i,a in enumerate(self.config.actions) if a.mode==mode and snap['safe'][i]]
                key=f'c{min(cs)-1}_{mode}' if cs else f'c48_{mode}'
                if key in self.config.keys:
                    i=self.config.keys.index(key)
                    result['nearest_same_width_neighbors'][mode]=dict(action=key,
                        lower=snap['lower'][i],upper=snap['upper'][i])
        return result
