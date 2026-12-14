"""Sequential one-GPU execution; no CUDA worker forking or QoS lookup."""
from pathlib import Path
import csv
import collections
import json
import statistics as st
from v76_io import read, write, fingerprint
from v80_common import csvout, context_at, schedules, immutable
from v84_policy import cases
from v87_local import config as stability_config
from v904_trace import run_trace
from v905_online import OnlineView


PROFILES = {'P35_A78': (35., .78), 'P31_A75': (31., .75), 'P28_A70': (28., .70),
            'P31_A79': (31., .79), 'P35_A80': (35., .80)}


def configure_profiles(args):
    from v905_config import generated_profiles
    PROFILES.update(generated_profiles(args))


def original_plan(args):
    result = []
    candidate = dict(name='cold_fantasy_l0.35_e0.35', prior='cold', length=.35,
        explore_fraction=.35, acquisition='frontier', lipschitz=None)
    for snr in args.snrs:
        for profile in args.profiles:
            p, a = PROFILES[profile]
            exploration = dict(next(c for c in cases(a, args.min_information, args.radius_c)
                if c['name'] == 'E_event_local'))
            # Fresh observations are available at every query; there is no
            # three-draw replay limit. GP, bounds and acquisition are unchanged.
            exploration['probe_draw_cap'] = args.pre_rounds + args.post_rounds + args.return_rounds + 10
            stability = stability_config()
            stability.update(local_step_c=args.radius_c, max_probe_queries=args.probe_budget,
                min_information=args.min_information)
            stability.pop('cqi_improvement_db',None)
            stability.update(retry_trigger='known_channel_change_then_current_GP_eligibility')
            for scenario, schedule in schedules(snr, args.pre_rounds, args.post_rounds, args.return_rounds):
                if scenario not in args.scenarios: continue
                for rep in range(args.runs):
                    for method in ('no_reset', 'reset'):
                        result.append(dict(profile=profile, candidate=candidate, thresholds=[p, a, args.delay_ms],
                            schedule=schedule, scenario=scenario, snr=snr, role='confirm', seed=args.seed + rep,
                            replicate=rep, method=method, watchdog=0, phase_budget=args.post_rounds,
                            record_snapshots=rep == 0, exploration=exploration, stability=stability))
    return result


def plan(args):
    return [dict(job,finisher=name,completion_radius_c=args.completion_radius_c,
        completion_per_arm=args.completion_per_arm)
        for job in original_plan(args) for name in args.finishers]


def execute(backend, job, guards, output, stop=lambda: False):
    trace_id = fingerprint(job)[:16]; root = Path(output) / 'traces' / trace_id
    immutable(root / 'job.json', job)
    if (root / 'summary.json').exists(): return read(root / 'summary.json')
    view = OnlineView(backend, job['snr'], job, guards)
    queries_before = backend.ledger.queries; images_before = backend.ledger.images
    print('V90_TRACE_BEGIN', trace_id, job['snr'], job['profile'], job['scenario'], job['method'], job['replicate'], flush=True)
    trace = run_trace(view, job, stop=stop,
        checkpoint=lambda value: write(dict(value, resume='Replay this incomplete trace with identical logical random seeds'), root / 'partial.json'))
    closing=trace['summary'].get('completion',{})
    csvout(closing.get('rows',[]),root/'completion_queries.csv')
    write(closing.get('snapshots',[]),root/'completion_snapshots.json')
    trace['summary']['completion']={k:v for k,v in closing.items() if k not in ('rows','snapshots')}
    for row in trace['rows']:
        row.update(view.query_records[row['round']])
        row['online_neural_query'] = backend.kind == 'fresh_online_frozen_neural_inference'
    gp_beta = job['candidate'].get('operating_accuracy_beta',3.2)
    confirm_beta = job['stability'].get('operating_accuracy_beta',3.2)
    protocol = ('V907 paired original/new endpoints with independent audit' if 'endpoint_comparison' in job
                else 'V906 operating Acc bounds sensitivity with original terminal and independent audit rules')
    summary = dict(trace['summary'], trace_id=trace_id, protocol=protocol,
        operating_acc_gp_beta=gp_beta,operating_acc_confirm_beta=confirm_beta,
        cached_QoS_queries=0, physical_calls_this_execution=backend.ledger.queries - queries_before,
        physical_images_this_execution=backend.ledger.images - images_before,
        all_control_tokens_fresh=all(row['new_gp_evidence'] for row in trace['rows']),
        control_neural_images=sum(row['neural_images'] for row in trace['rows']),
        control_model_calls=sum(row['neural_forward_calls'] for row in trace['rows']),
        reference_used_by_controller=False, source_previously_exposed_validation=True)
    # The inherited scorer had a full response grid. No such reference is
    # available during this online run: unknown convergence is N/A, not False.
    summary.update(terminal_stable=None, stable_phases=None, reference_r=None, last_gap=None,
        reference_convergence_evaluated=False,
        reference_scope='No full-grid optimum during control; optional posthoc curves are a separate output')
    for phase in summary.get('phases', []):
        phase.update(stable_last_window=None, first_stable_window_delay=None, last_gap=None)
    tail = trace['rows'][-10:]
    summary['terminal_operational_rate_stable'] = (bool(len(tail) == 10 and
        max(r['query_r'] for r in tail) - min(r['query_r'] for r in tail) <= 1/96 + 1e-12 and
        not any(r['raw_violation'] for r in tail)) if tail else None)
    if not summary['all_control_tokens_fresh']: raise RuntimeError('Online controller received duplicate feedback')
    csvout(trace['rows'], root / 'rounds.csv')
    write(trace['snapshots'], root / 'posterior_snapshots.json')
    write(summary, root / 'summary.json')  # completion marker is written last
    print('V90_TRACE_END', trace_id, summary['status'], summary['rounds'], summary['recommendation_status'], flush=True)
    return read(root / 'summary.json')


def reference_grid(backend, args, stop=lambda: False):
    """Optional posthoc neural measurements, strictly after every trace completes."""
    if args.reference_grid == 'none': return
    from v90_online import average_samples
    cs = list(range(6, 49)) if args.reference_grid == 'full' else [6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
    root = args.output / 'reference_after_control'; records = []
    for snr in args.snrs:
        for channel in ('awgn', 'rayleigh'):
            context = f'{channel}{snr:g}'
            for c in cs:
                for mode in ('quality', 'balanced', 'slim'):
                    if stop(): raise KeyboardInterrupt('Stopped during optional posthoc measurements')
                    key = f'c{c}_{mode}'; path = root / context / (key + '.json')
                    if path.exists(): row = read(path)
                    else:
                        panels = [backend.measure(context, key, 'prior', backend.roles['prior'],
                            ['posthoc reference', args.seed, snr, context, d], meta=dict(purpose='posthoc_reference_ONLY'))
                            for d in range(args.reference_draws)]
                        sample = average_samples(panels); mean = sample['values'].mean(0)
                        row = dict(context=context, snr=snr, action=key, c=c, mode=mode, r=c/96,
                            psnr=float(mean[0]), accuracy=float(mean[1]), latency=sample['latency'],
                            unique_images=len(sample['ids']), fresh_channel_draws=args.reference_draws,
                            policy_input=False, scope='Posthoc coarse/full grid on separate image role; mean feasibility only')
                        write(row, path)
                    records.append(row)
    csvout(records, args.output / 'posthoc_transceiver_grid.csv')


def collect(output):
    root = Path(output); records = []; events = []; errors = []; rounds_checked = 0
    for p in sorted((root / 'traces').glob('*/summary.json')):
        s = read(p); rr = []
        if p.with_name('rounds.csv').exists():
            with p.with_name('rounds.csv').open(encoding='utf-8-sig') as f: rr = list(csv.DictReader(f))
        def truth(v): return str(v).lower() in ('true', '1')
        count = 0; previous_store = None; tokens = set(); randomness = set()
        for t, row in enumerate(rr):
            rounds_checked += 1; pth, ath, dth = s['thresholds']
            bad = (float(row['psnr_db']) < pth, float(row['accuracy']) < ath, float(row['latency_ms']) > dth)
            count += any(bad)
            if any(bad) != truth(row['raw_violation']): errors.append((s['trace_id'], t, 'QoS accounting'))
            if abs(float(row['query_r']) - int(row['action'].split('_')[0][1:])/96) > 1e-12:
                errors.append((s['trace_id'], t, 'physical R'))
            if row['measurement_token'] in tokens or row['randomness_key'] in randomness or not truth(row['new_gp_evidence']):
                errors.append((s['trace_id'], t, 'reused physical evidence'))
            tokens.add(row['measurement_token']); randomness.add(row['randomness_key'])
            if s['method'] == 'no_reset':
                current = int(row['GP_store_observations'])
                if truth(row['reset_before_action']) or previous_store is not None and current != previous_store + 1:
                    errors.append((s['trace_id'], t, 'no-reset GP cleared'))
                previous_store = current
            if truth(row['reset_before_action']):
                if s['method']!='reset' or t==0 or not truth(rr[t-1]['channel_change_declared_after_action']):
                    errors.append((s['trace_id'],t,'reset without preceding known change'))
            if truth(row['automatic_change_detector_used']):
                errors.append((s['trace_id'],t,'automatic detector active'))
            if truth(row['online_neural_query']) and (int(row['neural_forward_calls']) < 1 or int(row['neural_images']) < 1):
                errors.append((s['trace_id'], t, 'neural forward missing'))
        if count != (s['violations'] or 0) or len(rr) != s['rounds']:
            errors.append((s['trace_id'], 'summary count'))
        declared=[int(row['round']) for row in rr if truth(row['channel_change_declared_after_action'])]
        expected_resets=[t+1 for t in declared if t+1<=len(rr)] if s['method']=='reset' else []
        if s['resets']!=expected_resets or s['declarations']!=declared:
            errors.append((s['trace_id'],'known declaration/reset timing'))
        if rr and abs(st.mean(float(r['query_r']) for r in rr) - s['mean_query_r']) > 1e-12:
            errors.append((s['trace_id'], 'physical query cost'))
        gate = s.get('recommendation', {})
        rec = dict(trace_id=s['trace_id'], snr=s['snr'], profile=s['profile'], scenario=s['scenario'],
            finisher=s['finisher'],
            method=s['method'], replicate=s['replicate'], status=s['status'], rounds=len(rr),
            mean_R=s.get('mean_query_r'), violations=count, recommendation_status=s['recommendation_status'],
            audit_passed=gate.get('status', '').startswith('certified'),
            audit_lower_R=gate.get('status') == 'certified_lower_r', recommended_R=gate.get('r'),
            final_operating_R=s.get('final_r'), control_neural_images=s['control_neural_images'],
            control_model_calls=s['control_model_calls'],initialization_queries=s.get('initialization_queries',s.get('warmup_observations',0)),
            qualification_queries=s.get('qualification_queries',s['guard'].get('qualification_queries',0)),
            max_R_queries=s.get('max_R_queries',0),
            audited_below_initial_seeds=s.get('audited_recommendation_below_initial_seeds',False),
            final_actual_R=float(rr[-1]['query_r']) if rr else None,
            last20_max_R_fraction=st.mean(float(v['query_r'])==.5 for v in rr[-20:]) if rr else None,
            stuck_at_max_R=bool(len(rr)>=20 and all(float(v['query_r'])==.5 for v in rr[-20:])),
            completion_queries=s.get('completion_queries',0),
            legacy_proposal_R=(s.get('legacy_end_proposal') or {}).get('r'),
            final_proposal_R=s.get('proposal',{}).get('r'),
            completion_status=s.get('completion',{}).get('status'),
            audit_beta=s.get('audit_beta'),
            completion_violations=0)
        cq=[]
        if p.with_name('completion_queries.csv').exists():
            with p.with_name('completion_queries.csv').open(encoding='utf-8-sig') as f:cq=list(csv.DictReader(f))
        rec['completion_violations']=sum(truth(v['raw_violation']) for v in cq)
        for field in ('beta_case','online_psnr_beta','online_acc_beta'):
            if field in s:rec[field]=s[field]
        previous_store=int(rr[-1]['GP_store_observations']) if rr else None
        for v in cq:
            if not (truth(v['selected_direct_gp_safe']) or truth(v['selected_current_empirical_certificate'])):
                errors.append((s['trace_id'],'unsafe terminal candidate'))
            if not truth(v['new_gp_evidence']) or v['measurement_token'] in tokens or v['randomness_key'] in randomness:
                errors.append((s['trace_id'],'repeated terminal feedback'))
            tokens.add(v['measurement_token']);randomness.add(v['randomness_key'])
            if int(v['GP_store_observations_after'])!=int(v['GP_store_observations'])+1:
                errors.append((s['trace_id'],'terminal GP history changed'))
            if previous_store is not None and int(v['GP_store_observations'])!=previous_store:
                errors.append((s['trace_id'],'terminal history does not continue control'))
            previous_store=int(v['GP_store_observations_after'])
        if len(cq)!=s.get('completion_queries',0):errors.append((s['trace_id'],'terminal cost mismatch'))
        records.append(rec)
        clock = 0; previous = s['schedule'][0][1]
        for n, ctx in s['schedule']:
            if ctx != previous and clock < len(rr):
                segment = rr[clock:clock+n]
                restored = next((i for i in range(max(0, len(segment)-4))
                    if not any(truth(r['raw_violation']) for r in segment[i:i+5])), None)
                events.append(dict(rec, change_round=clock+1, context=ctx,
                    recovery5_start_delay=restored,
                    recovery5_confirmation_delay=restored+4 if restored is not None else None,
                    post_violations=sum(truth(r['raw_violation']) for r in segment),
                    pre_R=float(rr[clock-1]['query_r']), final_R=float(segment[-1]['query_r'])))
            previous = ctx; clock += n
    csvout(records, root / 'all_results.csv'); csvout(events, root / 'shift_metrics.csv')
    groups = collections.defaultdict(list)
    for r in records:
        groups[(r.get('beta_case',''),r['finisher'],r['snr'],r['profile'],r['scenario'],r['method'])].append(r)
    agg = []
    for (case,variant,snr,profile,scenario,method), rr in sorted(groups.items()):
        active = [r for r in rr if r['rounds']]
        agg.append(dict(finisher=variant,snr=snr, profile=profile, scenario=scenario, method=method, planned=len(rr),
            completed=sum(r['status'] == 'completed' for r in rr), not_started=sum(r['rounds'] == 0 for r in rr),
            mean_R=st.mean(r['mean_R'] for r in active) if active else None,
            violations=sum(r['violations'] for r in rr), rounds=sum(r['rounds'] for r in rr),
            audit_passes=sum(r['audit_passed'] for r in rr), lower_R_audit_passes=sum(r['audit_lower_R'] for r in rr),
            mean_final_actual_R=st.mean(r['final_actual_R'] for r in active) if active else None,
            mean_initialization_queries=st.mean(r['initialization_queries'] for r in active) if active else None,
            mean_qualification_queries=st.mean(r['qualification_queries'] for r in rr),
            mean_last20_max_R_fraction=st.mean(r['last20_max_R_fraction'] for r in active) if active else None,
            stuck_at_max_R_count=sum(r['stuck_at_max_R'] for r in rr),
            completion_queries=sum(r['completion_queries'] for r in rr),
            completion_violations=sum(r['completion_violations'] for r in rr),
            mean_recommended_R=st.mean(r['recommended_R'] for r in rr if r['recommended_R'] is not None) if any(r['recommended_R'] is not None for r in rr) else None,
            legacy_guard_endpoints=sum(r['legacy_proposal_R']==.5 for r in rr),
            guard_repaired_and_audit_passed=sum(r['legacy_proposal_R']==.5 and r['audit_lower_R'] for r in rr),
            small_operating_but_guard_recommended=sum(r['final_actual_R'] is not None and r['final_actual_R']<.5 and r['recommended_R']==.5 for r in rr)))
        if case:
            for field in ('beta_case','online_psnr_beta','online_acc_beta'):
                agg[-1][field]=rr[0][field]
    csvout(agg, root / 'comparison.csv')
    result = dict(errors=errors, checked_rounds=rounds_checked, traces=len(records),
        statuses=dict(collections.Counter(r['status'] for r in records)),
        recommendations=dict(collections.Counter(r['recommendation_status'] for r in records)),
        scope='Physical query accounting and no-reset history; not a proof of GP calibration or safety')
    write(result,root/'audit_v904.json');write(result,root/'audit_v90.json')
    if errors: raise RuntimeError('Online accounting audit failed: ' + str(errors[:4]))
    return result
