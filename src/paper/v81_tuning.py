"""Development-only operating-target selection; thresholds never change online."""
import collections
import itertools
from pathlib import Path
import statistics as st

from lab_data import certificate
from v76_io import read, write, fingerprint
from v80_common import csvout, immutable, schedules
from v80_study import execute, job, develop_detector, confirm


def accuracy_values(text):
    values = [float(v) for v in text.split(',')]
    if not values or len(values) != len(set(values)) or any(not 0 < v < 1 for v in values):
        raise ValueError('Use distinct accuracy fractions, e.g. .75,.78,.785,.79')
    return sorted(values)


def profiles(budget):
    lengths = (.35,) if budget == 'smoke' else (.12, .22, .35)
    fractions = (.35,) if budget == 'smoke' else (.35, .70)
    return [dict(name=f'{prior}_fantasy_l{length:g}_e{fraction:g}', prior=prior,
                 length=length, acquisition='frontier', explore_fraction=fraction, lipschitz=None)
            for prior, length, fraction in itertools.product(('cold', 'paired'), lengths, fractions)]


def development_grid(bank, args, root, stop=lambda: False):
    """Enumerated DEV response surface is for target selection/scoring, not policy input."""
    root = Path(root)
    cells = []
    before = bank.audit_reads
    for role, context in itertools.product(('dev_fit', 'dev_check'), bank.contexts):
        for arm in bank.actions:
            if stop(): raise KeyboardInterrupt('Development grid interrupted')
            sample = bank.average(context, arm['key'], role)
            cert = certificate(sample, [args.psnr, 0., args.delay_ms], 3.2)
            cells.append(dict(role=role, context=context, action=arm['key'], c=arm['c'], mode=arm['mode'],
                r=arm['c']/96, mean=cert['mean'], lower=cert['lower'], latency_upper=cert['latency_upper'],
                n=cert['n'], beta=cert['beta']))
    assert bank.audit_reads == before
    write(cells, root/'development_grid.json')
    csvout(cells, root/'development_grid.csv')
    lookup = {(r['role'], r['context'], r['action']): r for r in cells}
    frontiers = []
    for accuracy, role, context in itertools.product(args.accuracies, ('dev_fit', 'dev_check'), bank.contexts):
        rr = [r for r in cells if r['role'] == role and r['context'] == context]
        base = [r for r in rr if r['lower'][0] >= args.psnr and r['latency_upper'] <= args.delay_ms]
        joint = [r for r in base if r['lower'][1] >= accuracy]
        key = lambda r: (r['r'], r['mean'][2], r['action'])
        b = min(base, key=key) if base else None
        j = min(joint, key=key) if joint else None
        frontiers.append(dict(accuracy=accuracy, role=role, context=context,
            feasible=bool(j), psnr_only_c=None if b is None else b['c'],
            joint_c=None if j is None else j['c'], joint_action=None if j is None else j['action'],
            extra_c_due_to_accuracy=None if b is None or j is None else j['c']-b['c'],
            joint_accuracy_mean=None if j is None else j['mean'][1],
            joint_accuracy_lower=None if j is None else j['lower'][1],
            mean_accuracy_slack_pp=None if j is None else 100*(j['mean'][1]-accuracy),
            lower_accuracy_slack_pp=None if j is None else 100*(j['lower'][1]-accuracy),
            psnr_lower_slack_db=None if j is None else j['lower'][0]-args.psnr,
            scope='development cohort normal-approximation finite-grid certificate, beta3.2'))
    csvout(frontiers, root/'constraint_frontiers.csv')
    write(dict(roles=['dev_fit', 'dev_check'], confirmation_accessed=False, audit_accessed=False,
               thresholds_fixed_within_each_trace=True, frontiers=frontiers), root/'frontiers.json')
    return cells, lookup, frontiers


def influence(accuracy, frontiers, args):
    rr = [r for r in frontiers if r['accuracy'] == accuracy]
    feasible = bool(rr) and all(r['feasible'] for r in rr)
    extra = [r['extra_c_due_to_accuracy'] for r in rr if r['extra_c_due_to_accuracy'] is not None]
    active = sum(v >= 1 for v in extra)/max(1, len(rr))
    folds = {role:any(r['role']==role and r['extra_c_due_to_accuracy'] is not None
                     and r['extra_c_due_to_accuracy']>=1 for r in rr)
             for role in dict.fromkeys(r['role'] for r in rr)}
    largest = max(extra, default=999)
    average = st.mean(extra) if extra else 999.
    return dict(grid_feasible=feasible, accuracy_active_fraction=active,
        mean_extra_c=average, max_extra_c=largest,
        accuracy_active_folds=folds,
        accuracy_influences_rate=feasible and bool(folds) and all(folds.values()) and active >= args.min_active_fraction
            and largest <= args.max_extra_channels and largest >= 1,
        target_extra_distance=abs(average-args.target_extra_channels))


def rank_rows(rows, lookup, args):
    """A safe but c48-stalled policy must not be labelled optimized/qualified."""
    done = [r for r in rows if r['status'] == 'completed']
    phases = [p for r in done for p in r['phases']]
    risk = sum(r['later_violations'] for r in done)/max(1, sum(r['rounds'] for r in done))
    stable = sum(p['stable_last_window'] for p in phases)/max(1, len(phases))
    progressed = 0; certified = 0; details = []
    for r in done:
        key = r['proposal']['action']
        p, a, d = r['thresholds']
        item = lookup.get((r['role'], r['schedule'][-1][1], key))
        passed = item is not None and item['lower'][0] >= p and item['lower'][1] >= a and item['latency_upper'] <= d
        progress = key is not None and r['proposal']['r'] < .5-1e-12
        progressed += progress; certified += bool(passed and progress)
        details.append(dict(trace_id=r['trace_id'], action=key, lower_r=progress,
                            own_development_cohort_certificate=bool(passed)))
    progress_fraction = progressed/max(1, len(rows))
    proxy_fraction = certified/max(1, len(rows))
    complete = len(done) == len(rows) and bool(rows)
    risk_ok = complete and risk <= args.development_risk
    optimized = risk_ok and progress_fraction >= args.min_progress_fraction and stable >= args.min_stable_fraction
    qualified = optimized and proxy_fraction >= args.min_proxy_fraction
    state = ('qualified_optimized' if qualified else 'incomplete_or_guard_infeasible' if not complete else
             'risk_exceeded' if not risk_ok else 'stagnated_guard' if progress_fraction < args.min_progress_fraction else
             'unstable_search' if stable < args.min_stable_fraction else 'certificate_proxy_failed')
    score = [len(rows)-len(done), max(0., risk-args.development_risk),
             max(0., args.min_progress_fraction-progress_fraction),
             max(0., args.min_proxy_fraction-proxy_fraction),
             max(0., args.min_stable_fraction-stable),
             st.mean(r['mean_query_r'] for r in done) if done else 1., risk]
    return dict(qualified=qualified, state=state, risk_qualified=risk_ok,
        optimized=optimized, completed=len(done), scheduled=len(rows), later_violation_rate=risk,
        stable_phase_fraction=stable, progress_fraction=progress_fraction,
        development_proxy_pass_fraction=proxy_fraction,
        mean_query_r=st.mean(r['mean_query_r'] for r in done) if done else 1.,
        raw_violations=sum(r['violations'] for r in done), score=score, proposal_checks=details)


def group_rank(results, lookup, frontiers, args):
    groups = collections.defaultdict(list)
    for r in results: groups[(r['thresholds'][1], r['candidate']['name'])].append(r)
    return [dict(accuracy=a, thresholds=[args.psnr, a, args.delay_ms], candidate=rr[0]['candidate'],
                 **rank_rows(rr, lookup, args), **influence(a, frontiers, args))
            for (a, name), rr in sorted(groups.items())]


def select_target(validation, args):
    eligible = [r for r in validation if r['accuracy'] > args.baseline_accuracy+1e-12
                and r['qualified'] and r['accuracy_influences_rate']]
    if not eligible:
        return dict(status='no_qualified_target', selected=None,
            reason='No development setting met risk, progress, stability, certificate proxy AND accuracy-influence criteria. No threshold was silently relaxed.')
    winner = min(eligible, key=lambda r: (r['target_extra_distance'], r['later_violation_rate'],
                 -r['development_proxy_pass_fraction'], r['mean_query_r'], -r['accuracy'], r['candidate']['name']))
    return dict(status='selected', selected=winner,
        reason='Development-only target: accuracy must influence required R, within the predeclared extra-channel budget; then prefer target-extra distance, risk and query cost.')


def develop(bank_spec, bank, args, root, protocol, stop=lambda: False):
    root = Path(root)
    cells, lookup, frontiers = development_grid(bank, args, root, stop)
    streams = schedules(args.snr, args.dev_pre, args.dev_post, development=True)
    configs = profiles(args.budget)
    jobs = [job(c, [args.psnr, a, args.delay_ms], schedule, scenario, args, 'dev_fit',
                rep, rep, 2, 16, 'declared_reset')
            for c, a, rep, (scenario, schedule) in itertools.product(configs, args.accuracies, range(args.dev_runs), streams)]
    screened = execute(bank_spec, jobs, root/'screen', dict(protocol, phase='accuracy_screen', jobs=jobs), args.jobs, stop=stop)
    screen = group_rank(screened, lookup, frontiers, args)
    write(screen, root/'screen_ranking.json'); csvout(screen, root/'screen_ranking.csv')
    shortlist = []
    for a in args.accuracies:
        shortlist += sorted([r for r in screen if r['accuracy'] == a], key=lambda r: (not r['qualified'], r['score'], r['candidate']['name']))[:args.shortlist]
    check_jobs = [job(r['candidate'], r['thresholds'], schedule, scenario, args, 'dev_check',
                     1000+rep, rep, 2, 16, 'declared_reset')
            for r, rep, (scenario, schedule) in itertools.product(shortlist, range(args.dev_runs), streams)]
    checked = execute(bank_spec, check_jobs, root/'check', dict(protocol, phase='accuracy_check', jobs=check_jobs,
                      screen_digest=fingerprint(screen)), args.jobs, stop=stop)
    validation = group_rank(checked, lookup, frontiers, args)
    choice = select_target(validation, args)
    baseline = min((r for r in validation if r['accuracy'] == args.baseline_accuracy),
                   key=lambda r: (not r['qualified'], r['score'], r['candidate']['name']))
    selected_profile = choice['selected']['candidate'] if choice['selected'] else baseline['candidate']
    targets = [args.baseline_accuracy]
    if choice['selected']: targets.append(choice['selected']['accuracy'])
    if args.include_anchor79: targets.append(.79)
    targets = sorted(set(targets))
    # The baseline, selected target and anchor use one matched profile.
    selections = []
    for a in targets:
        record = next((r for r in validation if r['accuracy'] == a and r['candidate'] == selected_profile), None)
        selections.append(dict(thresholds=[args.psnr, a, args.delay_ms], watchdog=2,
            prior=selected_profile['prior'], name=selected_profile['name'], candidate=selected_profile,
            qualified=bool(record and record['qualified']), development_watchdog=2,
            role='baseline' if a == args.baseline_accuracy else 'selected_target' if choice['selected'] and a == choice['selected']['accuracy'] else 'anchor79',
            matching_note='Same profile across accuracy thresholds; an untested matched anchor is not development-qualified.'))
    lock = dict(version='81.0', bank_fingerprint=bank.sha256, nominal_snr=args.snr,
        status=choice['status'], choice=choice, selected=selections, matched_profile=selected_profile,
        baseline_validation=baseline, screening=screen, validation=validation,
        accuracy_grid=args.accuracies, frontiers=frontiers, target_is_model_specific_diagnostic=True,
        selection_roles=['dev_fit', 'dev_check'], confirmation_accessed=False, audit_accessed=False,
        final_audit_rule='unchanged beta3.8 proposal -> one independent-role beta3.2 audit -> pass or abstain',
        criteria=dict(risk=args.development_risk, min_progress=args.min_progress_fraction,
            min_stable=args.min_stable_fraction, min_proxy=args.min_proxy_fraction,
            min_active_fraction=args.min_active_fraction, target_extra_c=args.target_extra_channels,
            max_extra_c=args.max_extra_channels),
        limitation='The frozen bank has been used in previous research; this is not a new independent neural training/generalization study.')
    if bank.audit_reads: raise RuntimeError('Audit accessed before locking the accuracy target')
    immutable(root.parent/'selection_lock.json', lock)
    csvout(validation, root/'validation_ranking.csv')
    print('V81_ACCURACY_SELECTION', dict(status=choice['status'], accuracy=None if not choice['selected'] else choice['selected']['accuracy'],
          profile=selected_profile['name'], confirm_thresholds=targets), flush=True)
    return lock


def detector(bank, args, root, protocol, stop=lambda: False):
    if args.detector_lock:
        locked = read(args.detector_lock)
        if locked['bank_fingerprint'] != bank.sha256: raise ValueError('Detector lock belongs to another bank')
        if set(args.pilots) - {r['pilot_n'] for r in locked['selected']}: raise ValueError('Detector pilot settings missing')
        immutable(Path(root).parent/'detector_lock.json', locked)
        return locked
    return develop_detector(bank, args, root, protocol, stop)
