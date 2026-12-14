"""Evaluate a causal policy; hidden channel and full grid are scoring-only."""
import numpy as np
from v76_io import fingerprint
from v80_common import context_at, changes, validate_schedule
from v80_detector import EvidenceDetector
from v80_policy import Controller,bounds
from v85_recovery import RecoveryController,NoEligibleAction
from v87_local import LocalController as StableController


def run_trace(bank,job,detector_lock=None,stop=lambda:False,checkpoint=lambda value:None):
    validate_schedule(job['schedule'],job['snr'])
    thresholds=job['thresholds'];role=job['role'];candidate=job['candidate']
    guard=bank.guard(thresholds)
    meta=dict(status='guard_infeasible',source_kind=bank.kind,model_digest=bank.selected,
              **job,guard=guard,audit_accessed=False,nominal_snr_constant=True)
    if not guard['passed']:
        return dict(summary=dict(meta,rounds=0,violations=None,mean_query_r=None,
                                 terminal_stable=False,optimized_final=False,recommendation_status='not_started'),
                    rows=[],snapshots=[])
    first=job['schedule'][0][1]
    prior=bank.prior(first,candidate['prior'])
    detector=None;guard_only=False
    if job['method'] in ('detected_reset','no_reset'):
        if detector_lock is None:raise ValueError('Lock detector development before confirmation')
        selected=next(r for r in detector_lock['selected'] if r['pilot_n']==job['pilot_n'])
        guard_only=not selected['qualified']
        if guard_only:
            return dict(summary=dict(meta,status='detector_unqualified',rounds=0,violations=None,
                mean_query_r=None,terminal_stable=False,optimized_final=False,recommendation_status='not_started'),rows=[],snapshots=[])
        detector=EvidenceDetector(selected['config'],bank.pilot_features())
    controller_args=(bank.actions,prior,candidate,thresholds,len(bank.roles[role]),guard,
                     ('no_reset' if job['method']=='legacy_no_reset' else job['method']),job['watchdog'],job['phase_budget'],detector,bank.draws)
    if 'exploration' in job:
        if job['exploration'].get('case_study_version') == 84:
            from v84_policy import EventController as AdaptiveController
        elif job['exploration'].get('case_study_version') == 83:
            from v83_policy import CaseController as AdaptiveController
        else:
            from v82_policy import AdaptiveController
        controller=AdaptiveController(*controller_args,exploration=job['exploration'])
    else:controller=Controller(*controller_args)
    if job['method']!='legacy_no_reset':controller=StableController(controller,job['stability'])
    seeds=[bank.get(first,key,t,job['seed'],role,job['pilot_n'])
           for key in guard['keys'] for t in (-3,-2,-1)]
    controller.seed(seeds)
    rows=[];pictures=[];previous=first
    total=sum(n for n,_ in job['schedule'])
    alarms=[];abort_reason=None
    for t in range(total):
        if stop():raise KeyboardInterrupt('Partial trace will replay deterministically on resume')
        try:key,reason,before=controller.decide(t)
        except NoEligibleAction as exc:
            abort_reason=str(exc);break
        if guard_only:key=guard['key'];reason='unqualified_detector_guard_only'
        # The chosen action is fixed before the evaluator retrieves current
        # channel measurements. Controller.decide has no context/shift argument.
        context=context_at(job['schedule'],t)
        sample=bank.get(context,key,t,job['seed'],role,job['pilot_n'])
        changed=context!=previous
        mean,bad,event,fresh,after=controller.observe(sample,t,
            declared_change=changed if job['method']=='declared_reset' else False)
        if event['alarm']:alarms.append(t+1)
        raw_ix=after.get('raw_incumbent',after['incumbent'])
        gp_incumbent=after['keys'][raw_ix] if raw_ix is not None else None
        ix=after['keys'].index(guard['key']) if guard_only or getattr(controller,'hold_guard',False) else after['incumbent']
        incumbent=after['keys'][ix] if ix is not None else None;inc_r=float(after['rates'][ix]) if ix is not None else None
        reference=bank.reference(context,thresholds,role)
        truth=reference['actions'][incumbent] if incumbent else dict(feasible=False,certified=False);ref=reference['r_star']
        row=dict(round=t+1,action=key,query_r=int(key.split('_')[0][1:])/96,
            incumbent_r_before_action=float(before['rates'][before['incumbent']]),
            incumbent=incumbent,incumbent_r=inc_r,safe_count=int(after['safe'].sum()),
            reason=reason,psnr_db=float(mean[0]),accuracy=float(mean[1]),latency_ms=float(mean[2]),
            selected_conditional_safe=bool(before.get('raw_safe',before['safe'])[before['keys'].index(key)]),
            selected_direct_gp_safe=bool(before['gp_safe'][before['keys'].index(key)]),
            selected_prequalified_guard=key in guard['keys'],
            psnr_violation=bad[0],accuracy_violation=bad[1],latency_violation=bad[2],raw_violation=any(bad),
            new_gp_evidence=fresh,measurement_token=sample['token'],
            pilot_evidence_token=sample['pilot_evidence_token'],new_pilot_evidence=event['new_pilot_evidence'],
            detected_after_action=event['alarm'],detector_state=event['detector_state'],
            pilot_z=float(event['pilot_z']),cusum=float(event['cusum']),
            reset_before_action=controller.last_reset_applied,reset_next_round=controller.pending,
            changed_after_action=changed,context_for_audit_only=context,reference_r=ref,
            incumbent_mean_feasible=truth['feasible'],incumbent_grid_certified=truth['certified'],
            certified_gap=inc_r-ref if truth['certified'] and ref is not None else None)
        qx=before['keys'].index(key)
        row.update(query_gp_psnr_lower=float(before['lower'][qx,0]),
            query_gp_accuracy_mean=float(before['mean'][qx,1]),
            query_gp_accuracy_lower=float(before['lower'][qx,1]),
            incumbent_gp_accuracy_lower=float(after['lower'][ix,1]) if ix is not None else None,
            incumbent_gp_psnr_lower=float(after['lower'][ix,0]) if ix is not None else None,
            accuracy_margin_pp=100*(float(mean[1])-thresholds[1]),
            psnr_margin_db=float(mean[0])-thresholds[0],
            binding_constraint_before=['psnr','accuracy','latency'][int(np.argmin([
                (before['lower'][qx,0]-thresholds[0])/.5,
                (before['lower'][qx,1]-thresholds[1])/.01,
                (thresholds[2]-before['upper'][qx,2])/1.]))])
        row.update(getattr(controller,'decision_meta',{}))
        row.setdefault('is_revalidation',False);row.setdefault('selected_operational_eligible',True)
        row.update(getattr(controller,'observation_meta',{}))
        if guard_only and 'exploration' in job:
            row.update(exploration_state='DETECTOR_UNQUALIFIED_GUARD_ONLY',exploration_paused=False,
                       gp_resolution_claim=False,resolution_gate_ready=False)
        row.update(gp_incumbent=gp_incumbent)
        rows.append(row)
        if job.get('record_snapshots') and (t in (0,4,9,19,39,59,79,99) or changed or controller.last_reset_applied or t==total-1):
            display=bounds(controller.gp,controller.store,thresholds,len(bank.roles[role]),guard,candidate,expansion=True)
            if isinstance(controller,StableController):display=controller.operational_snapshot(display)
            pictures.append(dict(round=t+1,keys=display['keys'],mean=display['mean'].tolist(),
                lower=display['lower'].tolist(),upper=display['upper'].tolist(),safe=display['safe'].tolist(),
                expanders=display['expanders'].tolist(),thresholds=thresholds,queried=key,incumbent=incumbent,
                context_for_audit_only=context,
                snapshot_scope='posterior and potential expanders after this observation; executed query selected before update'))
        if (t+1)%10==0:checkpoint(dict(completed_rounds=t+1,rows=rows,deterministic_replay_on_resume=True))
        previous=context
        if ix is None:
            abort_reason='No eligible action after observed safety failures';break
    phase_metrics=[];start=0
    for phase,(n,context) in enumerate(job['schedule']):
        rr=rows[start:start+n]
        if not rr:break
        window=rr[-min(10,len(rr)):]
        near=lambda row:row['certified_gap'] is not None and row['certified_gap']<=1/96+1e-12
        stable=all(near(row) for row in window)
        first_stable=None
        for lo in range(max(0,len(rr)-9)):
            if len(rr[lo:lo+10])==10 and all(near(row) for row in rr[lo:lo+10]):first_stable=lo;break
        phase_metrics.append(dict(phase=phase,context=context,rounds=len(rr),scheduled_rounds=n,
            violations=sum(r['raw_violation'] for r in rr),mean_query_r=float(np.mean([r['query_r'] for r in rr])),
            last_incumbent_r=rr[-1]['incumbent_r'],stable_last_window=stable,
            first_stable_window_delay=first_stable,last_gap=rr[-1]['certified_gap']))
        start+=n
    proposal=controller.proposal() if abort_reason is None else dict(action=None,r=None,beta=3.8)
    if guard_only:proposal=dict(action=guard['key'],r=.5,beta=3.8,reason='unqualified_detector_guard_only')
    gate=dict(status='development_not_audited',action=None,r=None,audit_accessed=False)
    if role=='confirm':
        if proposal['action'] is None:gate.update(status='abstain_no_proposal')
        else:
            cert=bank.audit(context_at(job['schedule'],total-1),proposal['action'],thresholds)
            passed=cert['passed'];optimized=proposal['r']<.5-1e-12
            status=('certified_lower_r' if optimized else 'certified_guard_only') if passed else 'abstain_audit_failed'
            gate=dict(status=status,action=proposal['action'] if passed else None,r=proposal['r'] if passed else None,
                      audit_accessed=True,audit_queries=1,certificate=cert,alternative_candidate_after_audit=False)
    violations=sum(r['raw_violation'] for r in rows)
    initial_exposure_misses=sum(r['raw_violation'] and r['changed_after_action'] for r in rows)
    summary=dict(meta,status='completed' if abort_reason is None else 'abstained_no_eligible_action',abort_reason=abort_reason,rounds=len(rows),scheduled_rounds=total,violations=violations,
        initial_prior_digest=fingerprint(prior),
        first_changed_exposure_violations=initial_exposure_misses,
        later_violations=violations-initial_exposure_misses,
        mean_query_r=float(np.mean([r['query_r'] for r in rows])),
        first_safe_count=rows[0]['safe_count'],last_safe_count=rows[-1]['safe_count'],
        final_r=rows[-1]['incumbent_r'],reference_r=rows[-1]['reference_r'],last_gap=rows[-1]['certified_gap'],
        terminal_stable=phase_metrics[-1]['stable_last_window'],
        stable_phases=sum(p['stable_last_window'] for p in phase_metrics),phases=phase_metrics,
        alarm_count=len(alarms),alarms=alarms,reset_count=len(controller.resets),resets=controller.resets,
        watchdog_rounds=sum(r['reason']=='violation_watchdog' for r in rows),
        unique_observations=sum(r['new_gp_evidence'] for r in rows),
        proposal=proposal,recommendation=gate,recommendation_status=gate['status'],
        recommended_r=gate['r'],optimized_final=gate['status']=='certified_lower_r',
        audit_accessed=gate['audit_accessed'],detector_guard_only=guard_only,
        warmup_observations=len(seeds),true_online_context_input=False,
        bounds_scope='empirical finite-grid GP; Lipschitz constants are operational assumptions, not proven bounds')
    if 'exploration' in job:
        summary.update(exploration_transitions=controller.transitions,pause_events=controller.pause_events,
            exploration_attempts=sum('safe_expander' in r['reason'] or 'safe_minimizer' in r['reason'] for r in rows),
            duplicate_exploration_attempts=sum(('safe_expander' in r['reason'] or 'safe_minimizer' in r['reason'])
                and not r['new_gp_evidence'] for r in rows),
            paused_rounds=sum(r['exploration_paused'] for r in rows),
            gp_resolved_rounds=sum(r['gp_resolution_claim'] for r in rows),
            guard_hold_rounds=sum(r['reason']=='latched_guard_hold' for r in rows))
    if job.get('exploration',{}).get('case_study_version') == 84:
        summary.update(event_driven=True,periodic_review_enabled=False,
            resume_events=controller.resume_events,
            large_jump_queries=sum(r['query_r']-r['incumbent_r']>6/96+1e-12 for r in rows),
            information_gated_holds=sum(r['reason']=='exploit_event_hold' for r in rows))
    summary.update(recovery_enabled=isinstance(controller,StableController),
        quarantine_events=getattr(controller,'quarantine_events',[]),release_events=getattr(controller,'release_events',[]),
        validation_events=getattr(controller,'validation_events',[]),recovery_events=getattr(controller,'events',[]),
        revalidation_queries=sum(r['is_revalidation'] for r in rows),
        revalidation_violations=sum(r['is_revalidation'] and r['raw_violation'] for r in rows),
        quarantine_fallback_queries=sum(r['reason']=='quarantine_fallback' for r in rows),
        stability_version=87 if isinstance(controller,StableController) else None,
        confirmation_queries=sum(r.get('is_confirmation',False) for r in rows),
        confirmation_violations=sum(r.get('is_confirmation',False) and r['raw_violation'] for r in rows),
        max_R_queries=sum(abs(r['query_r']-.5)<1e-12 for r in rows),
        last_40_max_R_queries=sum(abs(r['query_r']-.5)<1e-12 for r in rows[-40:]))
    return dict(summary=summary,rows=rows,snapshots=pictures)
