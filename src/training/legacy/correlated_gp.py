"""Image-clustered observation noise for a frozen V74 rate/budget GP.

Pure NumPy: this file never imports torch or reads model weights. Repeated
measurements of the same image are averaged; different actions on that image
are correlated rather than counted as independent population evidence.
"""
import math
import numpy as np


def aggregate_observations(observations):
    groups={}
    for observation in observations:
        m=observation['measurement'];image=m['image_statistics']
        if len(image['ids'])!=len(set(image['ids'])):raise ValueError('Duplicate IDs inside one measurement')
        if not len(image['ids'])==len(image['psnr'])==len(image['accuracy']):raise ValueError('Unaligned image arrays')
        group=groups.setdefault(observation['action'],dict(images={},timing=[],timing_sem=[]))
        for image_id,p,a in zip(image['ids'],image['psnr'],image['accuracy']):
            if not np.isfinite([p,a]).all() or not 0<=a<=1:raise ValueError('Invalid image observation')
            row=group['images'].setdefault(str(image_id),[0.,0.,0])
            row[0]+=p;row[1]+=a;row[2]+=1
        group['timing'].append(float(m['mean'][2]));group['timing_sem'].append(float(m['sem'][2]))
    records=[]
    for action,group in groups.items():
        ids=sorted(group['images']);n=len(ids)
        if n<2:raise ValueError('At least two unique images required')
        values=np.array([[p/count,a/count] for p,a,count in (group['images'][i] for i in ids)],float)
        latency=np.array(group['timing']);errors=values.std(0,ddof=1)/math.sqrt(n)
        errors[1]=max(errors[1],.5/n)
        timing_sem=max(.01,float(np.mean(group['timing_sem']))/math.sqrt(len(latency)),
            float(latency.std(ddof=1)/math.sqrt(len(latency))) if len(latency)>1 else 0.)
        records.append(dict(action=action,ids=ids,values=values,
            mean=np.r_[values.mean(0),latency.mean()],sem=np.r_[errors,timing_sem],n=n))
    return records


def cluster_noise(records,sem_floor=(.03,.003,.015)):
    """PSD sandwich covariance of the action-wise means, clustered by image.

    Each column is a centered influence vector for one action. The Gram matrix
    is PSD even when rotating panels overlap only partially. The diagonal
    equals the ordinary per-action SEM squared before the numerical floor.
    """
    if not records:return np.zeros((3,0,0))
    ids=sorted({i for row in records for i in row['ids']});position={k:i for i,k in enumerate(ids)}
    result=np.zeros((3,len(records),len(records)))
    for metric in range(2):
        influence=np.zeros((len(ids),len(records)))
        for j,row in enumerate(records):
            n=row['n'];indices=[position[i] for i in row['ids']]
            influence[indices,j]=(row['values'][:,metric]-row['mean'][metric])/math.sqrt(n*(n-1))
        result[metric]=influence.T@influence
        required=np.array([max(r['sem'][metric],sem_floor[metric])**2 for r in records])
        extra=np.maximum(0.,required-np.diag(result[metric]))
        # A nonzero population floor is also shared when the exact same images
        # are reused. An independent diagonal floor would still let repeated
        # actions on an all-correct panel multiply the apparent evidence.
        floor_basis=np.zeros_like(influence)
        for j,row in enumerate(records):
            floor_basis[[position[i] for i in row['ids']],j]=math.sqrt(extra[j]/row['n'])
        result[metric]+=floor_basis.T@floor_basis
    result[2]=np.diag([max(r['sem'][2],sem_floor[2])**2 for r in records])
    return result


class CorrelatedTrendGP:
    def __init__(self,keys,actions,prior,length_scale=.22,sem_floor=(.03,.003,.015)):
        if list(keys)!=prior['keys']:raise ValueError('Prior/action order mismatch')
        if not 0<length_scale<=1:raise ValueError('Invalid rate length scale')
        self.keys=list(keys);self.indices={k:i for i,k in enumerate(keys)}
        self.offset=np.asarray(prior['mean'],float);self.scale=np.asarray(prior['residual_scale'],float)
        cmax=max(a['c'] for a in actions);x=np.array([a['c']/cmax for a in actions])
        z=math.sqrt(5)*np.abs(x[:,None]-x[None,:])/length_scale
        k=(1+z+z*z/3)*np.exp(-z)
        same=np.array([[a['mode']==b['mode'] for b in actions] for a in actions])
        self.covariance=np.asarray(prior['mean_covariance'],float).copy()
        for m in range(3):self.covariance[m]+=k*same*np.outer(self.scale[:,m],self.scale[:,m])
        self.sem_floor=sem_floor;self.records=[];self.noise=None

    def posterior(self,observations):
        self.records=aggregate_observations(observations)
        mean=self.offset.copy();covariance=self.covariance.copy()
        self.noise=cluster_noise(self.records,self.sem_floor)
        if self.records:
            indices=np.array([self.indices[r['action']] for r in self.records])
            values=np.array([r['mean'] for r in self.records])
            for m in range(3):
                base=self.covariance[m];cross=base[:,indices]
                matrix=base[np.ix_(indices,indices)]+self.noise[m]
                matrix.flat[::len(indices)+1]+=1e-10
                chol=np.linalg.cholesky(matrix)
                alpha=np.linalg.solve(chol.T,np.linalg.solve(chol,values[:,m]-self.offset[indices,m]))
                mean[:,m]+=cross@alpha
                projected=np.linalg.solve(chol,cross.T)
                covariance[m]-=projected.T@projected
        variance=np.maximum(np.stack([np.diag(v) for v in covariance],axis=1),0.)
        return mean,variance,covariance


def certificate_aware_ranking(keys,mean,variance,thresholds,population_floor,certificate_images,
                             gp_sigma=3.2,certificate_sigma=3.452432937387534,
                             latency_weight=.005,min_probability=.5):
    if certificate_images<2 or not 0<=min_probability<=1:raise ValueError('Invalid certification budget')
    total=np.maximum(variance,np.asarray(population_floor)[None,:]**2)
    lower=mean-gp_sigma*np.sqrt(total);upper=mean+gp_sigma*np.sqrt(total)
    rows=[]
    for i,key in enumerate(keys):
        c=int(key.split('_',1)[0][1:]);p=float(np.clip(mean[i,1],0,1))
        # Predict a finite-cohort lower bound, rather than optimizing directly
        # against the online GP boundary. This is a ranking heuristic, not a
        # guarantee that another validation cohort will pass.
        cert_sem=max(.5/certificate_images,math.sqrt(max(p*(1-p),1e-8)/certificate_images))
        expected_lcb=p-certificate_sigma*cert_sem
        predictive_std=math.sqrt(total[i,1]+cert_sem**2)
        probability=.5*(1+math.erf((expected_lcb-thresholds[1])/max(1e-12,predictive_std)/math.sqrt(2)))
        safe=bool(lower[i,0]>=thresholds[0] and lower[i,1]>=thresholds[1] and upper[i,2]<=thresholds[2])
        rows.append(dict(action=key,c=c,mode=key.split('_',1)[1],gp_safe=safe,
            mean_psnr_db=float(mean[i,0]),mean_accuracy=p,mean_latency_ms=float(mean[i,2]),
            psnr_lower=float(lower[i,0]),accuracy_lower=float(lower[i,1]),latency_upper=float(upper[i,2]),
            predicted_certificate_accuracy_lower=expected_lcb,
            predicted_certificate_pass_probability=probability,
            eligible=bool(safe and probability>=min_probability),
            objective=float(c/96+latency_weight*mean[i,2])))
    return sorted(rows,key=lambda r:(not r['eligible'],r['objective'],-r['predicted_certificate_pass_probability']))


def candidate_plan(proposal,allowed_modes):
    c=int(proposal.split('_',1)[0][1:]);mode=proposal.split('_',1)[1]
    if 'quality' not in allowed_modes:raise ValueError('Quality fallback must be available')
    values=[proposal]
    if mode!='quality':values.append(f'c{c}_quality')
    offsets=(4,12,24) if mode=='quality' else (4,12)
    values += [f'c{min(48,c+d)}_quality' for d in offsets]+['c48_quality']
    return list(dict.fromkeys(values))
