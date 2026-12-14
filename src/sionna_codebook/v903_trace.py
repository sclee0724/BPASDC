"""Known-change experiment: choose first, expose changed channel, then declare."""
import numpy as np
from v80_common import validate_schedule, context_at
from v80_policy import bounds
from v84_policy import EventController
from v85_recovery import NoEligibleAction
from v90_control import KnownShiftController


def run_trace(view,job,stop=lambda:False,checkpoint=lambda x:None):
    validate_schedule(job['schedule'],job['snr'])
    thresholds=job['thresholds'];guard=view.guard(thresholds)
    meta=dict(**job,source_kind=view.kind,model_digest=view.selected,guard=guard,
        automatic_change_detector_used=False,change_information='known after first changed-channel exposure',
        nominal_snr_constant=True,true_online_channel_label_input=False)
    if not guard['passed']:
        return dict(summary=dict(meta,status='guard_infeasible',rounds=0,violations=None,mean_query_r=None,
            final_r=None,proposal=dict(action=None,r=None),recommendation_status='not_started',
            recommendation=dict(status='not_started'),resets=[],reset_count=0,declarations=[]),rows=[],snapshots=[])
    prior=view.prior(job['schedule'][0][1],job['candidate']['prior'])
    base=EventController(view.actions,prior,job['candidate'],thresholds,len(view.roles['confirm']),guard,
        'no_reset',0,job['phase_budget'],None,view.draws,exploration=job['exploration'])
    controller=KnownShiftController(base,job['method'],job['stability'])
    first=job['schedule'][0][1]
    seeds=view.initial_samples(first,guard) if hasattr(view,'initial_samples') else [view.get(first,key,t,job['seed'],'confirm') for key in guard['keys'] for t in (-3,-2,-1)]
    controller.seed(seeds)
    rows=[];pictures=[];previous=first;abort=None;total=sum(n for n,c in job['schedule'])
    for t in range(total):
        if stop():raise KeyboardInterrupt('Incomplete trace replays with deterministic logical seeds')
        try:key,reason,before=controller.decide(t)
        except NoEligibleAction as exc:abort=str(exc);break
        # Neither a future change flag nor the current hidden channel is given
        # to decide(). The first changed packet therefore uses the old policy.
        context=context_at(job['schedule'],t)
        sample=view.get(context,key,t,job['seed'],'confirm')
        changed=context!=previous
        mean,bad,event,fresh,after=controller.observe(sample,t,declared_change=changed)
        ix=after['incumbent'];inc=after['keys'][ix] if ix is not None else None
        q=before['keys'].index(key)
        row=dict(round=t+1,action=key,query_r=int(key.split('_')[0][1:])/96,reason=reason,
            incumbent_r_before_action=float(before['rates'][before['incumbent']]),
            incumbent=inc,incumbent_r=float(after['rates'][ix]) if ix is not None else None,
            safe_count=int(after['safe'].sum()),psnr_db=float(mean[0]),accuracy=float(mean[1]),latency_ms=float(mean[2]),
            psnr_violation=bad[0],accuracy_violation=bad[1],latency_violation=bad[2],raw_violation=any(bad),
            new_gp_evidence=fresh,measurement_token=sample['token'],
            selected_conditional_safe=bool(before.get('raw_safe',before['safe'])[q]),
            selected_direct_gp_safe=bool(before['gp_safe'][q]),selected_prequalified_guard=key in guard['keys'],
            query_gp_psnr_lower=float(before['lower'][q,0]),query_gp_accuracy_mean=float(before['mean'][q,1]),
            query_gp_accuracy_lower=float(before['lower'][q,1]),
            reset_before_action=controller.last_reset_applied,reset_next_round=controller.pending,
            changed_after_action=changed,context_for_audit_only=context,
            accuracy_margin_pp=100*(float(mean[1])-thresholds[1]),psnr_margin_db=float(mean[0])-thresholds[0])
        row.update(controller.decision_meta);row.update(controller.observation_meta)
        row.pop('forced_seed_by_no_reset_alarm',None)
        row.update(exploration_policy='V90_known_shift_local_SafeBO',
            monitoring='current-action QoS and externally declared channel changes; no automatic detector')
        rows.append(row)
        if job.get('record_snapshots') and (t in (0,4,9,19,39,59,79,99) or changed or controller.last_reset_applied or t==total-1):
            display=controller.operational_snapshot(bounds(controller.gp,controller.store,thresholds,
                len(view.roles['confirm']),guard,job['candidate'],expansion=True))
            pictures.append(dict(round=t+1,keys=display['keys'],mean=display['mean'].tolist(),
                lower=display['lower'].tolist(),upper=display['upper'].tolist(),safe=display['safe'].tolist(),
                expanders=display['expanders'].tolist(),thresholds=thresholds,queried=key,incumbent=inc,
                context_for_audit_only=context,snapshot_scope='Saved posterior after the executed observation; no reference grid'))
        if (t+1)%10==0:checkpoint(dict(completed_rounds=t+1,rows=rows))
        previous=context
        if ix is None:abort='No eligible action after measured failures';break
    proposal=controller.proposal() if abort is None else dict(action=None,r=None,beta=3.8)
    gate=dict(status='abstain_no_proposal',action=None,r=None,audit_accessed=False)
    if proposal['action'] is not None:
        cert=view.audit(context_at(job['schedule'],total-1),proposal['action'],thresholds)
        passed=cert['passed'];low=proposal['r']<.5-1e-12
        status=('certified_lower_r' if low else 'certified_guard_only') if passed else 'abstain_audit_failed'
        gate=dict(status=status,action=proposal['action'] if passed else None,r=proposal['r'] if passed else None,
            certificate=cert,audit_accessed=True,audit_queries=1,alternative_candidate_after_audit=False)
    phases=[];clock=0
    for n,ctx in job['schedule']:
        rr=rows[clock:clock+n]
        if not rr:break
        phases.append(dict(context=ctx,rounds=len(rr),scheduled_rounds=n,
            violations=sum(r['raw_violation'] for r in rr),mean_query_r=float(np.mean([r['query_r'] for r in rr])),
            last_incumbent_r=rr[-1]['incumbent_r']))
        clock+=n
    seed_min=min(int(k.split('_')[0][1:])/96 for k in guard['keys'])
    summary=dict(meta,status='completed' if abort is None else 'abstained_no_eligible_action',abort_reason=abort,
        rounds=len(rows),scheduled_rounds=total,violations=sum(r['raw_violation'] for r in rows),
        first_changed_exposure_violations=sum(r['raw_violation'] and r['changed_after_action'] for r in rows),
        mean_query_r=float(np.mean([r['query_r'] for r in rows])) if rows else None,
        final_r=rows[-1]['incumbent_r'] if rows else None,phases=phases,
        declarations=controller.declarations,reset_count=len(controller.resets),resets=controller.resets,
        initialization_variant=job.get('initialization_variant','baseline'),
        lowest_qualified_initial_R=seed_min,
        final_actual_below_initial_seeds=bool(rows and rows[-1]['query_r']<seed_min-1e-12),
        audited_recommendation_below_initial_seeds=bool(gate.get('r') is not None and gate['r']<seed_min-1e-12),
        qualification_queries=view.qualification_queries if hasattr(view,'qualification_queries') else 0,
        initialization_queries=len(seeds),initialization_images=sum(len(q['ids']) for q in seeds),
        warmup_observations=len(seeds),unique_observations=sum(r['new_gp_evidence'] for r in rows),
        proposal=proposal,recommendation=gate,recommendation_status=gate['status'],
        recommended_r=gate['r'],audit_accessed=gate['audit_accessed'],
        recovery_events=controller.events,quarantine_events=controller.quarantine_events,
        validation_events=controller.validation_events,confirmation_queries=sum(r['is_confirmation'] for r in rows),
        max_R_queries=sum(r['query_r']==.5 for r in rows),
        comparison_scope='Shared current-channel physical-certificate renewal; reset alone clears GP and reanchors; no-reset retains GP and cursor')
    return dict(summary=summary,rows=rows,snapshots=pictures)
