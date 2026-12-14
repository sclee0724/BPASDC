"""Per-SNR detector fit/check on DEV only; never manufacture qualification."""
import itertools
import numpy as np
from v76_io import fingerprint
from v80_common import context_at,pair_for_snr
from v80_detector import EvidenceDetector
from v79_detector import detection_metrics


def run_profile(bank,config,role,runs=3):
    awgn,ray=bank.contexts
    streams=[('stationary_awgn',[(120,awgn)]),('stationary_rayleigh',[(120,ray)]),
        ('shift',[(60,awgn),(100,ray)]),('roundtrip',[(60,awgn),(100,ray),(60,awgn)])]
    out=[];features=bank.pilot_features()
    for rep,(name,schedule) in itertools.product(range(runs),streams):
        seed=(3000 if role=='dev_fit' else 5000)+rep
        detector=EvidenceDetector(config,features)
        detector.initialize([bank.get(schedule[0][1],'c48_quality',t,seed,role,16) for t in (-3,-2,-1)])
        alarms=[]
        for t in range(sum(n for n,c in schedule)):
            sample=bank.get(context_at(schedule,t),'c48_quality',t,seed,role,16)
            if detector.update(sample,t)['alarm']:alarms.append(t+1)
        out.append(dict(role=role,replicate=rep,scenario=name,**detection_metrics(alarms,schedule)))
    return out


def score(rows):
    sham=[r for r in rows if r['scenario'].startswith('stationary')]
    shifted=[r for r in rows if not r['scenario'].startswith('stationary')]
    misses=sum(r['missed_changes'] for r in shifted);extra=sum(r['extra_alarms'] for r in shifted)
    false=sum(r['alarm_count'] for r in sham);rate=false/sum(r['rounds'] for r in sham)
    delay=[d for r in shifted for d in r['matched_delays'] if d is not None]
    return dict(qualified=misses==0 and extra==0 and rate<=.001,missed=misses,extra=extra,
        sham_alarms=false,sham_rate=rate,p95_delay=float(np.quantile(delay,.95)) if delay else 999.)


def develop(bank,runs=3):
    grid=[dict(threshold=h,allowance=a,rebase_window=3,cooldown=5,route_confirmations=rc,route_confidence=.9)
        for h,a,rc in itertools.product((10.,14.,20.,28.),(1.5,2.),(3,4))]
    candidates=[]
    for cfg in grid:
        rows=run_profile(bank,cfg,'dev_fit',runs)
        candidates.append(dict(config=cfg,**score(rows)))
    chosen=min(candidates,key=lambda r:(not r['qualified'],r['missed'],r['sham_alarms'],r['extra'],r['p95_delay'],-r['config']['threshold']))
    check_rows=run_profile(bank,chosen['config'],'dev_check',runs);checked=score(check_rows)
    selected=dict(chosen,pilot_n=16,qualified=bool(chosen['qualified'] and checked['qualified']))
    return dict(version='88-per-SNR-DEV-detector',bank_fingerprint=bank.sha256,selected=[selected],
        candidates=candidates,independent_check=checked,check_traces=check_rows,
        feature_role='calibration',fit_role='dev_fit',check_role='dev_check',
        confirmation_used=False,audit_used=False,
        note='A failed DEV check is retained as unqualified; no second candidate chosen after checking.')
