"""Bounded endpoint completion. GP/search/audit rules are not modified.

Legacy beta3.8 is a pre-audit selection gate, not the original independent
audit's beta (3.2). We retain a valid lower-R legacy proposal. Only guard-only
endpoints are repaired, using already current-channel beta3.2-qualified points.
The single independent beta3.2 audit is still called by the trace AFTER the
candidate is frozen. No audit values or reference curves enter this module.
"""
import numpy as np
from v80_policy import bounds
from v85_recovery import panel_certificate

FINISHERS={'legacy':0,'aligned0':0,'local12':12,'local24':24}


def rate(key):return int(key.split('_')[0][1:])/96


def snapshot(controller,expansion=False):
    return bounds(controller.gp,controller.store,controller.thresholds,controller.n,
        controller.guard,controller.candidate,expansion=expansion)


def current_keys(controller):
    return sorted((k for k in controller.panels if k not in controller.blocked and
        controller._qualified(k) and rate(k)<.5-1e-12),key=lambda k:(rate(k),k))


def proposal(controller,key,source):
    cert=panel_certificate(controller.panels[key],controller.thresholds,3.2)
    if not controller._qualified(key) or key in controller.blocked or not cert['passed']:
        raise RuntimeError('Terminal selection lost its current-channel certificate')
    return dict(action=key,r=rate(key),beta=3.2,selection_beta=3.2,audit_beta=3.2,
        empirical_certificate=cert,safety_epoch=controller.epoch,eligibility=source,
        final_independent_audit_pending=True)


def finalize(controller,view,job,total,context,stop=lambda:False):
    name=job['finisher'];budget=FINISHERS[name];old=controller.proposal()
    result=dict(original_proposal=old,proposal=old,rows=[],snapshots=[],finisher=name,
        budget=budget,status='legacy_unchanged',audit_data_reads=0,reference_data_reads=0,
        beta_GP=3.2,beta_operating_certificate=3.2,beta_optional_strict_check=3.8,
        beta_independent_audit=3.2,initialization='Original max-R seeds only',
        pre_audit_gate_change='Current beta3.2-qualified candidates may reach the unchanged independent beta3.2 audit')
    if name=='legacy' or old['action'] is None or old['r']<.5-1e-12:return result
    keys=current_keys(controller)
    if not keys:
        result['status']='no_current_nonmax_certificate';return result
    anchor=(controller.center_key if controller.center_key in keys else keys[0])
    c0=int(anchor.split('_')[0][1:]);mode=anchor.split('_')[1]
    radius=job['completion_radius_c'];limit=min(47,c0+radius)
    result.update(anchor=anchor,local_min_c=c0,local_max_c=limit,
        decoder_mode=mode,status='aligned_current_candidate')
    candidates=[f'c{c}_{mode}' for c in range(c0,limit+1)]
    attempts={k:0 for k in candidates};reasons=[]

    def strict_keys():
        return [k for k in candidates if k in current_keys(controller) and
            panel_certificate(controller.panels[k],controller.thresholds,3.8)['passed']]

    # Confirm only original-GP-safe or currently physically-qualified actions.
    # A larger c is NOT automatically considered safe (the NN is nonmonotone).
    while len(result['rows'])<budget and not strict_keys():
        if stop():raise KeyboardInterrupt('Stopped during bounded terminal confirmation')
        raw=snapshot(controller);eligible=controller._safe_mask(raw);chosen=None
        for k in candidates:
            if k in controller.blocked or attempts[k]>=job['completion_per_arm']:continue
            if not eligible[raw['keys'].index(k)]:continue
            # Holding an already sampled operating point indefinitely cannot
            # remove its fixed-image uncertainty floor. Allocate new evidence
            # to eligible neighbours instead; never lower beta to force a pass.
            if k==anchor and len(controller.panels.get(k,{}))>=2:continue
            chosen=k;break
        if chosen is None:
            reasons.append('no_further_original_safe_local_candidate');break
        i=raw['keys'].index(chosen)
        before=dict(GP_store_observations=len(controller.store.rows),
            selected_direct_gp_safe=bool(raw['gp_safe'][i]),
            selected_current_empirical_certificate=controller._qualified(chosen),
            GP_psnr_mean=float(raw['mean'][i,0]),GP_psnr_lower=float(raw['lower'][i,0]),
            GP_accuracy_mean=float(raw['mean'][i,1]),GP_accuracy_lower=float(raw['lower'][i,1]))
        if not (before['selected_direct_gp_safe'] or before['selected_current_empirical_certificate']):
            raise RuntimeError('Completion attempted an action without unchanged safety eligibility')
        sample=view.completion_get(context,chosen,len(result['rows']))
        # Same update and failure veto as control, with no declaration/reset.
        controller._is_validation=False;controller._is_revalidation=False
        mean,bad,event,fresh,after=controller.observe(sample,total+len(result['rows']),False)
        attempts[chosen]+=1
        cert=controller.certificates.get(chosen)
        strict=panel_certificate(controller.panels[chosen],controller.thresholds,3.8) if chosen in controller.panels else None
        row=dict(completion_round=len(result['rows'])+1,action=chosen,query_r=rate(chosen),
            psnr_db=float(mean[0]),accuracy=float(mean[1]),latency_ms=float(mean[2]),
            raw_violation=any(bad),psnr_violation=bad[0],accuracy_violation=bad[1],latency_violation=bad[2],
            new_gp_evidence=fresh,measurement_token=sample['token'],context_for_audit_only=context,
            randomness_seed=sample['randomness_seed'],randomness_key=sample['randomness_key'],
            neural_forward_calls=sample['neural_forward_calls'],neural_images=sample['neural_images'],
            current_certificate=cert,strict_certificate=strict,
            strict_precheck_passed=bool(strict and len(controller.panels.get(chosen,{}))>=2 and strict['passed']),
            GP_store_observations_after=len(controller.store.rows),**before)
        result['rows'].append(row)
        if not fresh:raise RuntimeError('Repeated terminal evidence token')
        updated=snapshot(controller,True)
        result['snapshots'].append(dict(completion_round=len(result['rows']),keys=updated['keys'],
            mean=updated['mean'].tolist(),lower=updated['lower'].tolist(),upper=updated['upper'].tolist(),
            queried=chosen,phase='terminal_completion',context_for_audit_only=context))
    strict=strict_keys()
    qualified=[k for k in candidates if k in current_keys(controller)]
    if strict:
        key=min(strict,key=lambda k:(rate(k),k));source='Current-channel beta3.8 physical precheck; unchanged independent beta3.2 audit still required'
        result['status']='local_strict_candidate_ready'
    elif qualified:
        key=min(qualified,key=lambda k:(rate(k),k));source='Current-channel operating beta3.2 certificate; unchanged independent beta3.2 audit still required'
        result['status']='aligned_candidate_requires_independent_audit'
    else:
        result['proposal']=controller.proposal();result['status']='local_candidates_lost_eligibility'
        result['stop_reasons']=reasons;return result
    result['proposal']=proposal(controller,key,source)
    result['stop_reasons']=reasons
    return result
