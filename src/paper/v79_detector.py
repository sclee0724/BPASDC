"""Causal pilot CUSUM with finite-panel scaling and multi-observation rebasing."""
import math
import numpy as np


class PilotDetector:
    def __init__(self,threshold=10.,allowance=1.5,rebase_window=3,cooldown=5,
            calibration_features=None,route_confirmations=3,route_confidence=.9):
        if threshold<=0 or allowance<=0 or rebase_window<2 or cooldown<0:
            raise ValueError('Invalid detector parameters')
        self.h=float(threshold);self.allowance=float(allowance)
        self.rebase_window=int(rebase_window);self.cooldown=int(cooldown)
        self.center=None;self.reference_n=0;self.reference_se=None
        self.g=0.;self.last=-1000;self.pending=[];self.rebasing=False
        self.floors=np.array([.15,.15]);self.events=[]
        self.features={} if calibration_features is None else {k:np.asarray(v,float) for k,v in calibration_features.items()}
        self.route_confirmations=int(route_confirmations);self.route_confidence=float(route_confidence)
        if self.route_confirmations<2 or not .5<self.route_confidence<1:raise ValueError('Invalid observed-route hysteresis')
        self.route_reference=None;self.route_candidate=None;self.route_streak=0

    def route(self,link,n):
        if not self.features:return None,0.
        names=list(self.features);logp=[];distance=[]
        for name in names:
            mu=self.features[name];scales=np.maximum([.5,.4],self.standard_error(mu[1],n))
            z=(link-mu)/scales;logp.append(float(-.5*z@z-np.log(scales).sum()));distance.append(float(np.linalg.norm(z)))
        if min(distance)>4.5:return None,0.
        weights=np.exp(np.array(logp)-max(logp));weights/=weights.sum();i=int(np.argmax(weights))
        return names[i],float(weights[i])

    @staticmethod
    def observation(sample):
        link=sample.get('telemetry')
        if link is None:return None
        link=np.asarray(link,float)
        n=int(sample.get('pilot_images_observed',len(sample['ids'])))
        if link.shape!=(2,) or not np.isfinite(link).all() or link[1]<0 or n<2:
            raise ValueError('Invalid received pilot statistics')
        return link,n

    @staticmethod
    def standard_error(spread,n):
        return np.array([spread/math.sqrt(n),spread/math.sqrt(2*(n-1))])

    def rebase(self,observations):
        if not observations:return
        self.center=np.median(np.array([v for v,n in observations]),axis=0)
        # Repeated cached panels are not new independent packets. Do not
        # multiply the effective panel size by the number of baseline rounds.
        self.reference_n=min(n for v,n in observations)
        self.reference_se=self.standard_error(self.center[1],self.reference_n)
        self.g=0.
        name,confidence=self.route(self.center,self.reference_n)
        self.route_reference=name if confidence>=self.route_confidence else None
        self.route_candidate=None;self.route_streak=0

    def initialize(self,samples):
        seen=set();observed=[]
        for sample in samples:
            token=sample.get('token')
            if token in seen:continue
            seen.add(token);item=self.observation(sample)
            if item is not None:observed.append(item)
        self.rebase(observed)

    def update(self,sample,prediction=None,variance=None,round_index=0):
        item=self.observation(sample)
        if item is None:
            return dict(alarm=False,cusum=self.g,pilot_z=0.,detector_state='missing_pilot',
                detector_scale=None,detector_center=None if self.center is None else self.center.tolist())
        link,n=item
        if self.center is None:
            self.rebase([item])
            return dict(alarm=False,cusum=0.,pilot_z=0.,detector_state='initializing',
                detector_scale=None,detector_center=self.center.tolist())
        # Keep the baseline's own finite-panel uncertainty. A change to a
        # broader channel does not retrospectively make old pilots noisier.
        # The half-baseline floor limits precision claims from a tiny sample SD.
        spread=max(float(link[1]),.5*float(self.center[1]),.05)
        current_se=self.standard_error(spread,n)
        scale=np.sqrt(current_se**2+self.reference_se**2+self.floors**2)
        z=float(np.max(np.abs(link-self.center)/scale))
        observed_route,confidence=self.route(link,n);alarm_source=None
        if self.rebasing:
            self.pending.append(item)
            state='rebasing'
            if len(self.pending)>=self.rebase_window:
                self.rebase(self.pending);self.rebasing=False;self.pending=[];state='rebased'
            value=0.;alarm=False
        elif round_index-self.last<=self.cooldown:
            self.g=0.;value=0.;alarm=False;state='cooldown'
        else:
            if observed_route is not None and confidence>=self.route_confidence and observed_route!=self.route_reference:
                self.route_streak=self.route_streak+1 if self.route_candidate==observed_route else 1
                self.route_candidate=observed_route
            else:self.route_candidate=None;self.route_streak=0
            self.g=max(0.,self.g+z-self.allowance);value=self.g
            route_alarm=self.route_streak>=self.route_confirmations
            alarm=self.g>self.h or route_alarm;state='tracking'
            if alarm:
                self.last=round_index;self.g=0.;self.rebasing=True;self.pending=[]
                self.events.append(int(round_index)+1);state='alarm_rebase_pending'
                alarm_source='repeated_observed_route' if route_alarm else 'normalized_cusum'
        return dict(alarm=bool(alarm),cusum=float(value),pilot_z=z,detector_state=state,
            detector_scale=scale.tolist(),detector_center=self.center.tolist(),alarm_source=alarm_source,
            observed_route=observed_route,route_confidence=confidence,route_reference=self.route_reference,
            route_streak=self.route_streak)


def detection_metrics(alarms,schedule,max_delay=10):
    """One matched alarm per true change; evaluation only, never policy input."""
    total=sum(n for n,c in schedule);changes=[];start=0;previous=schedule[0][1]
    for n,context in schedule:
        if context!=previous:changes.append(start+1)
        previous=context;start+=n
    remaining=list(alarms);delays=[]
    for i,change in enumerate(changes):
        end=min(change+max_delay,(changes[i+1]-1) if i+1<len(changes) else total)
        matches=[a for a in remaining if change<=a<=end]
        if matches:
            matched=min(matches);remaining.remove(matched);delays.append(matched-change)
        else:delays.append(None)
    return dict(changes=changes,matched_delays=delays,missed_changes=sum(d is None for d in delays),
        unmatched_alarms=remaining,extra_alarms=len(remaining),alarm_count=len(alarms),rounds=total)
