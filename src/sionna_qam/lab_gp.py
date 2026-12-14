"""Finite-grid empirical SafeOpt with image-clustered noise (NumPy only)."""
import copy
import math
import numpy as np

METRIC_SCALE=np.array([1.,.02,1.])


def action(key):
    c,mode=key.split('_',1)
    return dict(key=key,c=int(c[1:]),mode=mode)


def domain():
    return [action(f'c{c}_{m}') for m in ('slim','balanced','quality') for c in range(6,49)]


def interp(cs,c):
    cs=np.asarray(cs,float)
    if not cs[0]<=c<=cs[-1] or np.any(np.diff(cs)<=0):raise ValueError('Unbracketed rate')
    w=np.zeros(len(cs))
    if c==cs[-1]:w[-1]=1.;return w
    j=max(0,np.searchsorted(cs,c,side='right')-1)
    f=(c-cs[j])/(cs[j+1]-cs[j]);w[j]=1-f;w[j+1]=f
    return w


def kernel(actions,length,rho=0.,family='matern'):
    x=np.array([a['c']/48 for a in actions])
    d=np.abs(x[:,None]-x[None,:])/length
    if family=='rbf':k=np.exp(-.5*d*d)
    else:
        d=d*math.sqrt(5);k=(1+d+d*d/3)*np.exp(-d)
    mode=np.array([[a['mode']==b['mode'] for b in actions] for a in actions])
    return k*(rho+(1-rho)*mode)


def paired_prior(actions,prior_panels,checks):
    """Anchor population level at c40; estimate rate effects on paired images.

    Cohort hardness differences are not treated as independent function-shape
    errors at every rate. Kernel discrepancy is estimated from paired rate
    differences on the separate calibration cohort. This remains an empirical
    prior fit, not a theorem or independent coverage evaluation.
    """
    n=len(actions);mean=np.zeros((n,3));scales=np.zeros((n,3));cov=np.zeros((3,n,n))
    modes=list(dict.fromkeys(a['mode'] for a in actions))
    np_=len(prior_panels[modes[0]]['ids']);nc=len(checks[modes[0]][40]['ids'])
    influence_p=[np.zeros((np_,n)) for _ in range(2)]
    influence_c=[np.zeros((nc,n)) for _ in range(2)]
    diagnostics=[]
    for mode in modes:
        p=prior_panels[mode];cs=p['cs'];samples=np.asarray(p['values'],float)
        anchor=samples.transpose(0,2,1)@interp(cs,40)
        ca=np.asarray(checks[mode][40]['values'],float)
        wp=np_/(np_+nc);wc=1-wp
        level=wp*anchor.mean(0)+wc*ca.mean(0)
        observed_cs=sorted(checks[mode]);shape_errors=[]
        for c in observed_cs:
            measured=np.asarray(checks[mode][c]['values'])-ca
            predicted=samples.transpose(0,2,1)@interp(cs,c)-anchor
            bias=measured.mean(0)-predicted.mean(0)
            sem=np.sqrt(measured.var(0,ddof=1)/nc+predicted.var(0,ddof=1)/np_)
            shape_errors.append((np.abs(bias)+1.645*sem)/3.2)
            diagnostics.append(dict(mode=mode,c=c,paired_shape_bias=bias.tolist(),paired_shape_sem=sem.tolist()))
        for i,a in enumerate(actions):
            if a['mode']!=mode:continue
            weights=interp(cs,a['c']);relative=samples.transpose(0,2,1)@weights-anchor
            mean[i,:2]=level+relative.mean(0)
            mean[i,2]=np.asarray(p['latency'])@weights
            for m in range(2):
                influence_p[m][:,i]=(wp*(anchor[:,m]-anchor[:,m].mean())+
                    relative[:,m]-relative[:,m].mean())/math.sqrt(np_*(np_-1))
                influence_c[m][:,i]=wc*(ca[:,m]-ca[:,m].mean())/math.sqrt(nc*(nc-1))
                scales[i,m]=max((.25,.008)[m],np.interp(a['c'],observed_cs,np.array(shape_errors)[:,m]))
            scales[i,2]=max(.08,float(np.max(p['latency_sem'])))
            cov[2,i,i]=float(np.sum((weights*np.asarray(p['latency_sem']))**2))
    for m in range(2):cov[m]=influence_p[m].T@influence_p[m]+influence_c[m].T@influence_c[m]
    return dict(keys=[a['key'] for a in actions],mean=mean.tolist(),mean_covariance=cov.tolist(),
        residual_scale=scales.tolist(),paired_diagnostics=diagnostics,
        fit_scope='development paired-rate trend; not an independent coverage certificate')


def legacy_prior(calibration):
    p=copy.deepcopy(calibration['prior'])
    p['residual_scale']=np.sqrt(np.asarray(p['residual_scale'])**2+
        np.asarray(calibration['discrepancy_std'])**2).tolist()
    return p


def cold_prior(actions):
    n=len(actions)
    return dict(keys=[a['key'] for a in actions],mean=np.tile([30.,.75,15.],(n,1)).tolist(),
        mean_covariance=np.zeros((3,n,n)).tolist(),residual_scale=np.tile([6.,.12,3.],(n,1)).tolist(),
        fit_scope='predeclared broad cold-start prior; no offline lower-rate function values')


def restrict_prior(prior,keys):
    ix=[prior['keys'].index(k) for k in keys]
    p=copy.deepcopy(prior)
    p.update(keys=keys,mean=np.asarray(prior['mean'])[ix].tolist(),
        residual_scale=np.asarray(prior['residual_scale'])[ix].tolist(),
        mean_covariance=np.asarray(prior['mean_covariance'])[:,ix][:,:,ix].tolist())
    return p


class Store:
    def __init__(self):
        self.rows=[];self.seen=set();self.version=0;self.ids=None;self.groups={}

    def add(self,sample):
        if sample['token'] in self.seen:return False
        ids=tuple(sample['ids']);values=np.asarray(sample['values'],float)
        if values.shape!=(len(ids),2) or len(ids)<2 or len(set(ids))!=len(ids) or not np.isfinite(values).all():
            raise ValueError('Invalid image sample')
        if (values[:,1]<0).any() or (values[:,1]>1).any():raise ValueError('Invalid correctness')
        if self.ids is None:self.ids=ids
        if self.ids!=ids:raise ValueError('Aligned full image panels required')
        row=dict(sample,values=values)
        self.rows.append(row);self.seen.add(sample['token']);self.version+=1
        g=self.groups.setdefault(sample['action'],dict(total=np.zeros_like(values),count=0,times=[],sem=[]))
        g['total']+=values;g['count']+=1;g['times'].append(sample['latency']);g['sem'].append(sample['latency_sem'])
        return True

    def trim(self,count):
        if len(self.rows)<=count:return
        rows=self.rows[-count:];version=self.version+1
        self.__init__()
        for row in rows:self.add(row)
        self.version=version

    def statistics(self,keys):
        selected=[k for k in keys if k in self.groups]
        if not selected:return selected,np.zeros((0,3)),np.zeros((3,0,0))
        values=np.stack([self.groups[k]['total']/self.groups[k]['count'] for k in selected])
        n=values.shape[1];mean=np.empty((len(selected),3));mean[:,:2]=values.mean(1)
        noise=np.zeros((3,len(selected),len(selected)))
        for m in range(2):
            centered=values[:,:,m]-mean[:,m,None]
            noise[m]=centered@centered.T/(n*(n-1))
            floor=(.03,.003)[m]
            extra=np.sqrt(np.maximum(0.,floor**2-np.diag(noise[m])))
            noise[m]+=np.outer(extra,extra)
        for i,k in enumerate(selected):
            g=self.groups[k];mean[i,2]=np.mean(g['times'])
            sem=max(.02,np.mean(g['sem'])/math.sqrt(len(g['times'])),
                np.std(g['times'],ddof=1)/math.sqrt(len(g['times'])) if len(g['times'])>1 else 0.)
            noise[2,i,i]=sem*sem
        return selected,mean,noise


class GP:
    def __init__(self,actions,prior,profile):
        self.actions=actions;self.keys=[a['key'] for a in actions];self.profile=profile
        self.offset=np.asarray(prior['mean'],float);self.base=np.asarray(prior['mean_covariance'],float).copy()
        k=kernel(actions,profile['length'],profile.get('rho',0.),profile.get('kernel','matern'))
        scales=np.asarray(prior['residual_scale'],float)
        for m in range(3):
            self.base[m]+=k*np.outer(scales[:,m],scales[:,m])
            # Same prior for reset and no-reset. Clearing old observations
            # reopens uncertainty about a regime-wide offset; no oracle prior.
            self.base[m]+=profile.get('offset_std',[0.,0.,0.])[m]**2
        self.cache=None

    def posterior(self,store):
        if self.cache is not None and self.cache[0]==(id(store),store.version):return self.cache[1:]
        keys,y,noise=store.statistics(self.keys)
        mean=self.offset.copy();cov=self.base.copy()
        if keys:
            ix=np.array([self.keys.index(k) for k in keys])
            for m in range(3):
                cross=self.base[m][:,ix];matrix=self.base[m][np.ix_(ix,ix)]+noise[m]
                matrix.flat[::len(ix)+1]+=1e-9
                chol=np.linalg.cholesky(matrix)
                alpha=np.linalg.solve(chol.T,np.linalg.solve(chol,y[:,m]-self.offset[ix,m]))
                mean[:,m]+=cross@alpha
                project=np.linalg.solve(chol,cross.T);cov[m]-=project.T@project
        var=np.maximum(0.,np.stack([np.diag(c) for c in cov],1))
        self.cache=((id(store),store.version),mean,var,cov)
        return mean,var,cov


def snapshot(gp,store,thresholds,beta,pool_n,guard_key,guard_passed,expansion=True,guard_keys=None,*,accuracy_beta=None,psnr_beta=None):
    mean,var,cov=gp.posterior(store)
    metric_multipliers = (beta if psnr_beta is None else psnr_beta,
                          beta if accuracy_beta is None else accuracy_beta, beta)
    metric_beta = beta if accuracy_beta is None and psnr_beta is None else np.array(metric_multipliers)
    population=np.array([.05,.4/math.sqrt(pool_n),.02])
    total=np.maximum(var,population**2)
    lo=mean-metric_beta*np.sqrt(total);hi=mean+metric_beta*np.sqrt(total)
    p,a,t=thresholds
    safe=(lo[:,0]>=p)&(lo[:,1]>=a)&(hi[:,2]<=t)
    gp_safe=safe.copy()
    if guard_passed:
        for key in guard_keys or [guard_key]:safe[gp.keys.index(key)]=True
    rates=np.array([v['c']/96 for v in gp.actions]);cost=rates+gp.profile.get('latency_weight',0)*mean[:,2]
    incumbent=None
    if safe.any():
        candidates=np.flatnonzero(safe)
        incumbent=int(min(candidates,key=lambda i:(cost[i],mean[i,2],gp.keys[i])))
    minimizers=safe&(cost<=cost[incumbent]+1e-12) if incumbent is not None else safe.copy()
    expanders=np.zeros(len(safe),bool);gain=np.zeros(len(safe),int)
    if expansion and safe.any():
        ix=np.flatnonzero(safe);fm=np.broadcast_to(mean,(len(ix),)+mean.shape).copy()
        fv=np.broadcast_to(var,(len(ix),)+var.shape).copy()
        for m,direction in enumerate((1.,1.,-1.)):
            cross=cov[m][:,ix].T;den=var[ix,m]+population[m]**2
            fantasy_beta = metric_multipliers[m]
            fm[:,:,m]+=cross/den[:,None]*(direction*fantasy_beta*np.sqrt(var[ix,m]))[:,None]
            fv[:,:,m]-=cross**2/den[:,None]
        fv=np.maximum(fv,population**2)
        fl=fm-metric_beta*np.sqrt(fv);fu=fm+metric_beta*np.sqrt(fv)
        newly=(fl[:,:,0]>=p)&(fl[:,:,1]>=a)&(fu[:,:,2]<=t)&~safe
        if gp.profile['acquisition']=='frontier':
            newly &= rates[None,:]<rates[incumbent]-1e-12
        gain[ix]=newly.sum(1);expanders[ix]=gain[ix]>0
    margins=np.c_[lo[:,0]-p,lo[:,1]-a,t-hi[:,2]]/METRIC_SCALE
    widths=(hi-lo)/METRIC_SCALE
    binding=np.argmin(margins,axis=1)
    score=widths[np.arange(len(safe)),binding]
    if gp.profile['acquisition']=='width':score=widths.max(1)
    return dict(keys=gp.keys,mean=mean,var=var,cov=cov,lower=lo,upper=hi,safe=safe,gp_safe=gp_safe,
        minimizers=minimizers,expanders=expanders,gain=gain,score=score,incumbent=incumbent,
        rates=rates,population_floor=population)


def select(snap,store,max_draws,explore=True,capacity=None):
    if snap['incumbent'] is None:return None,'abstain_no_certified_action'
    if not explore:return snap['incumbent'],'exploit_incumbent'
    counts=np.array([store.groups.get(k,{}).get('count',0) for k in snap['keys']])
    cap=np.minimum(max_draws,np.asarray(capacity)) if capacity is not None else max_draws
    active=snap['safe']&(snap['expanders']|snap['minimizers'])&(counts<cap)
    ix=np.flatnonzero(active)
    if not len(ix):return snap['incumbent'],'exploit_no_informative_safe_candidate'
    i=int(max(ix,key=lambda j:(snap['score'][j]/math.sqrt(1+counts[j]),snap['gain'][j],-snap['rates'][j])))
    return i,('safe_expander' if snap['expanders'][i] else 'safe_minimizer')


def profiles():
    base=dict(beta=3.2,length=.22,rho=0.,kernel='matern',prior='paired',acquisition='frontier',latency_weight=0.,
        offset_std=[3.,.06,1.],explore_fraction=.7,confidence_label='primary_3.2')
    variants=[('v76_reference',dict(prior='legacy',length=.12,acquisition='width',latency_weight=.005)),
        ('legacy_frontier',dict(prior='legacy',length=.12)),('paired_l12',dict(length=.12)),
        ('paired_l22',{}),('paired_l35',dict(length=.35)),('paired_rho35',dict(rho=.35)),
        ('paired_beta26',dict(beta=2.6,confidence_label='exploratory_relaxed_2.6')),
        ('paired_beta38',dict(beta=3.8,confidence_label='conservative_3.8')),
        ('paired_width',dict(acquisition='width'))]
    variants += [('cold_l22',dict(prior='cold',offset_std=[0.,0.,0.])),
        ('cold_l35',dict(prior='cold',length=.35,offset_std=[0.,0.,0.]))]
    return [dict(base,**changes,name=name) for name,changes in variants]
