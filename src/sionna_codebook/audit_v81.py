"""Audit target locking, fixed thresholds, all-status safety reporting and final gates."""
import argparse
from pathlib import Path
from v76_io import read, write, fingerprint
from v80_common import validate_schedule
from v81_plot import rows


def audit(root):
    root=Path(root);errors=[];checked=0;guard_cases=0
    settings=read(root/'settings.json');lock=read(root/'selection_lock.json')
    if lock['confirmation_accessed'] or lock['audit_accessed']:errors.append('Target selection accessed confirmation/audit')
    if lock['bank_fingerprint']!=settings['bank_fingerprint']:errors.append('Bank mismatch')
    selected=lock['choice']['selected']
    if selected and (not selected['qualified'] or not selected['accuracy_influences_rate']):errors.append('Invalid target selected')
    if bool(selected)!=(lock['status']=='selected'):errors.append('Selection state mismatch')
    if any(r['candidate']!=lock['matched_profile'] for r in lock['selected']):errors.append('Unmatched comparison profiles')
    for r in lock['validation']:
        if r['qualified'] and (not r['optimized'] or not r['risk_qualified']):errors.append('Stalled candidate labelled qualified')
    for stage in ('development/screen','development/check','confirm'):
        protocol=root/stage/'protocol.json'
        if not protocol.exists():continue
        stored_protocol=read(protocol)
        if stored_protocol['settings_digest']!=fingerprint(settings):errors.append('Settings/protocol digest mismatch')
        if stage=='confirm' and stored_protocol['selection_digest']!=fingerprint(lock):errors.append('Selection changed after confirmation started')
        jobs=stored_protocol['jobs'];expected={fingerprint(j)[:16]:j for j in jobs}
        paths=list((root/stage/'traces').glob('*/summary.json'))
        if len(paths)!=len(expected):errors.append(stage+': incomplete job coverage')
        for p in paths:
            s=read(p);j=expected.get(s['trace_id'])
            if j is None:errors.append('Unknown job '+str(p));continue
            if any(s[k]!=v for k,v in j.items()):errors.append('Job metadata changed '+str(p))
            validate_schedule(s['schedule'],settings['args']['snr'])
            if s['status']=='guard_infeasible':guard_cases+=1;continue
            rr=rows(p.parent/'rounds.csv');checked+=len(rr);bad=0
            if len(rr)!=s['rounds']:errors.append('Round count mismatch '+str(p))
            pt,at,dt=s['thresholds']
            for r in rr:
                violation=float(r['psnr_db'])<pt or float(r['accuracy'])<at or float(r['latency_ms'])>dt
                if (r['raw_violation']=='True')!=violation:errors.append('Hidden violation '+str(p))
                if abs(float(r['accuracy_margin_pp'])-100*(float(r['accuracy'])-at))>1e-8:errors.append('Accuracy threshold changed online')
                bad+=violation
            if bad!=s['violations']:errors.append('Violation aggregate mismatch '+str(p))
            if stage!='confirm' and s['audit_accessed']:errors.append('Audit leak before locking target')
            if stage=='confirm':
                if s['candidate']!=lock['matched_profile'] or s['thresholds'] not in [r['thresholds'] for r in lock['selected']]:
                    errors.append('Unmatched profile or accuracy target in confirmation')
                gate=s['recommendation']
                if not gate['audit_accessed'] or gate['audit_queries']!=1:errors.append('Invalid final audit count')
                cert=gate['certificate'];passed=cert['lower'][0]>=pt and cert['lower'][1]>=at and cert['latency_upper']<=dt
                if cert['beta']!=3.2 or cert['n']!=1250 or s['proposal']['beta']!=3.8:errors.append('Final audit confidence protocol changed')
                if passed!=cert['passed']:errors.append('Final certificate flag mismatch')
                if gate['action'] is not None and not passed:errors.append('Failed recommendation published')
                if gate['alternative_candidate_after_audit']:errors.append('Post-audit candidate switch')
    out=dict(version='81.0',errors=errors,checked_metric_rounds=checked,guard_infeasible_cases=guard_cases,
        fixed_accuracy_target=True,selection_status=lock['status'],selected_accuracy=None if not selected else selected['accuracy'],
        neural_training=False,notes='Finite cached-bank audit, not a theorem or new neural measurement.')
    write(out,root/'audit_v81.json');return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.output);print(result)
    from v81_plot import diagnostics
    diagnostics(a.output)
    raise SystemExit(bool(result['errors']))
