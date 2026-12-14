"""Compare paired Acc-beta cases after each has a terminal status."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

from v76_io import read
from v80_common import csvout
from v906_experiment import CASES


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def trace_key(record):
    return tuple(record[key] for key in ('snr', 'profile', 'scenario', 'method', 'replicate'))


def report(output, case_names):
    matched = {}
    grouped = defaultdict(list)
    for name in case_names:
        root = output / name
        settings = read(root / 'settings.json')
        status = read(root / 'run_status.json')
        if status['status'] != 'completed' or status['accounting']['errors']:
            raise ValueError(f'Incomplete or invalid case: {name}')
        gp_beta, confirm_beta = CASES[name]
        args = settings['args']
        if (args['acc_gp_beta'], args['acc_confirm_beta']) != (gp_beta, confirm_beta):
            raise ValueError(f'Unexpected Acc-beta settings for {name}')
        comparable = {key:value for key,value in args.items()
                      if key not in ('acc_gp_beta', 'acc_confirm_beta', 'output')}
        identity = (comparable, settings['execution'], settings['code'],
                    read(root / 'model_provenance.json'), read(root / 'data_roles.json'))
        if not matched:
            expected = identity
        elif identity != expected:
            raise ValueError(f'Non-beta settings differ for {name}')

        for record in rows(root / 'all_results.csv'):
            key = trace_key(record)
            case_key = (key, name)
            if case_key in matched:
                raise ValueError(f'Duplicate trial in {name}: {key}')
            trace = root / 'traces' / record['trace_id']
            summary = read(trace / 'summary.json')
            audit = summary['recommendation'].get('certificate') or {}
            if audit and (audit['beta'] != 3.2 or audit.get('accuracy_beta', 3.2) != 3.2):
                raise ValueError(f'Unexpected independent audit beta in {trace}')
            rr = rows(trace / 'rounds.csv') if int(record['rounds']) else []
            terminal = rr[-20:]
            cert_lo = audit.get('lower', [None, None])
            is_pass = record['audit_passed'] == 'True'
            acc_violations = sum(r['accuracy_violation'] == 'True' for r in rr)
            detail = dict(record, case=name, acc_gp_beta=gp_beta, acc_confirm_beta=confirm_beta,
                          acc_violations=acc_violations, audit_pass=is_pass, audit_accuracy_lower=cert_lo[1],
                          terminal_mean_R=mean(float(r['query_r']) for r in terminal) if terminal else None,
                          terminal_mean_psnr=mean(float(r['psnr_db']) for r in terminal) if terminal else None,
                          terminal_mean_accuracy=mean(float(r['accuracy']) for r in terminal) if terminal else None)
            matched[case_key] = detail
            grouped[key[:4] + (name,)].append(detail)

    keys = sorted({key for key, _ in matched})
    if any((key,name) not in matched for key in keys for name in case_names):
        raise ValueError('Case plans do not contain the same paired trials')
    details = []
    for key in keys:
        baseline = matched.get((key, 'base'), {})
        for name in case_names:
            item = matched[(key, name)]
            end_r = item['terminal_mean_R']
            base_r = baseline.get('terminal_mean_R')
            item['terminal_R_delta_vs_base'] = end_r - base_r if end_r is not None and base_r is not None else None
            item['acc_violations_delta_vs_base'] = (item['acc_violations'] - baseline['acc_violations']
                                                   if baseline and item['rounds'] != '0' and baseline['rounds'] != '0'
                                                   else None)
            details.append(item)

    def average(data, field):
        values = [float(r[field]) for r in data if r[field] not in (None, '')]
        return mean(values) if values else None

    table = []
    for (snr,profile,scenario,method,name), group in sorted(grouped.items()):
        started = [r for r in group if int(r['rounds'])]
        table.append(dict(snr=snr,profile=profile,scenario=scenario,method=method,case=name,
                          acc_gp_beta=CASES[name][0],acc_confirm_beta=CASES[name][1],
                          planned=len(group),started=len(started),
                          guard_infeasible=sum(r['status']=='guard_infeasible' for r in group),
                          audit_passes=sum(r['audit_pass'] for r in group),
                          lower_R_audit_passes=sum(r['audit_lower_R']=='True' for r in group),
                          control_rounds=sum(int(r['rounds']) for r in group),
                          acc_violations=sum(r['acc_violations'] for r in group),
                          total_qos_violations=sum(int(r['violations']) for r in group),
                          terminal_mean_R=average(group,'terminal_mean_R'),
                          terminal_psnr=average(group,'terminal_mean_psnr'),
                          terminal_acc=average(group,'terminal_mean_accuracy'),
                          recommendation_mean_R_when_passed=average(group,'recommended_R'),
                          terminal_R_delta_vs_base=average(group,'terminal_R_delta_vs_base')))
    csvout(details, output / 'acc_beta_paired_traces.csv')
    csvout(table, output / 'acc_beta_comparison.csv')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('cases', nargs='+', choices=tuple(CASES))
    args = parser.parse_args()
    if len(args.cases) != len(set(args.cases)):
        parser.error('Each beta case may only be listed once')
    report(args.output, args.cases)
    print('V906_SWEEP_COMPLETED', args.output / 'acc_beta_comparison.csv', flush=True)
