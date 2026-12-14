"""No oracle stopping, no false evidence-pause convergence, locked comparisons."""
import argparse
from pathlib import Path
from v76_io import read,write,fingerprint
from v81_plot import rows
from audit_v81 import audit as accuracy_audit


def audit(root):
    root=Path(root);base=accuracy_audit(root);errors=list(base['errors'])
    lock=read(root/'exploration_selection_lock.json');checked=0;claims=0;pauses=0
    if lock['confirmation_accessed'] or lock['audit_accessed']:errors.append('Exploration selection leaked future evaluation')
    for stage in ('exploration_development/screen','exploration_development/check','confirm'):
        p=root/stage/'protocol.json'
        if not p.exists():continue
        protocol=read(p);expected={fingerprint(j)[:16] for j in protocol['jobs']}
        paths=list((root/stage/'traces').glob('*/summary.json'))
        if {read(p)['trace_id'] for p in paths}!=expected:errors.append(stage+': job coverage mismatch')
        if stage=='confirm' and protocol['exploration_selection_digest']!=fingerprint(lock):errors.append('Exploration lock changed')
        for p in paths:
            s=read(p)
            if s['status']!='completed':continue
            rr=rows(p.parent/'rounds.csv');checked+=len(rr)
            for r in rr:
                claim=r['gp_resolution_claim']=='True';pause=r['exploration_state']=='EVIDENCE_PAUSE'
                claims+=claim;pauses+=pause
                if claim and (r['optimistic_lower_rate_candidates']!='0' or r['resolution_gate_ready']!='True'):
                    errors.append('Unjustified GP resolution claim '+s['trace_id'])
                if claim and pause:errors.append('Budget pause mislabelled as GP resolution')
                if r['reason']=='latched_guard_hold' and r['action']!=s['guard']['key']:errors.append('Safety hold did not use guard')
                if r['reset_before_action']=='True' and r['exploration_policy']!='periodic_v81' and r['exploration_state'] not in ('SEARCH','DETECTOR_UNQUALIFIED_GUARD_ONLY'):
                    errors.append('Reset did not reopen exploration')
            probes=sum('safe_expander' in r['reason'] or 'safe_minimizer' in r['reason'] for r in rr)
            duplicates=sum(('safe_expander' in r['reason'] or 'safe_minimizer' in r['reason']) and r['new_gp_evidence']!='True' for r in rr)
            if probes!=s['exploration_attempts'] or duplicates!=s['duplicate_exploration_attempts']:errors.append('Probe aggregate mismatch')
    result=dict(version='82.0',errors=errors,checked_exploration_rounds=checked,
        gp_resolved_rounds=claims,evidence_pause_rounds=pauses,accuracy_audit=base,
        controller_reference_input=False,neural_training=False,
        note='Empirical finite-bank audit; a pause does not certify global optimality.')
    write(result,root/'audit_v82.json');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.output);print(result)
    from v82_plot import diagnostics
    diagnostics(a.output)
    raise SystemExit(bool(result['errors']))
