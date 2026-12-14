"""Fresh-pilot DEV calibration. No neural QoS table or confirmation access."""
import itertools
from pathlib import Path
import numpy as np
from lab_data import digest
from v76_io import read, write
from v80_common import pair_for_snr
from v88_detector import run_profile, score
from v89_online import pilot_packets, seed_for


class PilotCalibrationView:
    def __init__(self, snr, seed):
        self.snr = snr; self.seed = seed; self.contexts = list(pair_for_snr(snr))
        self.sha256 = digest(['V89 fresh pilot calibration', snr, seed, 4096, 16])
        self.features = {}
        for ctx in self.contexts:
            channel = 'awgn' if ctx.startswith('awgn') else 'rayleigh'
            q = pilot_packets(snr, channel, 4096, seed_for(['pilot-calibration', seed, snr, ctx]))
            self.features[ctx] = [float(q.mean()), float(q.std(ddof=1))]

    def pilot_features(self): return self.features

    def get(self, context, key, index, run, role, pilot_n=16):
        if role not in ('dev_fit', 'dev_check'): raise ValueError('DEV-only detector calibration')
        channel = 'awgn' if context.startswith('awgn') else 'rayleigh'
        tag = ['detector DEV', self.seed, self.snr, role, run, index]
        q = pilot_packets(self.snr, channel, pilot_n, seed_for(tag))
        token = digest([tag, context, q.tolist()])
        return dict(ids=tuple(f'pilot_packet:{i}' for i in range(pilot_n)), token=token,
            telemetry=np.array([q.mean(), q.std(ddof=1)]), pilot_images_observed=pilot_n,
            pilot_evidence_token=token)


def develop(snr, args, path):
    path = Path(path)
    view = PilotCalibrationView(snr, args.seed)
    protocol = dict(calibration_fingerprint=view.sha256, runs=args.detector_runs,
        scope='Pilot-only physical simulation; fresh per-packet noise/fading; no neural QoS measurements',
        fit='dev_fit', check='dev_check', confirmation_used=False, audit_used=False)
    if path.exists():
        old = read(path)
        if old['protocol'] != protocol: raise ValueError('Detector calibration changed; use a new output')
        return old
    grid = [dict(threshold=h, allowance=a, rebase_window=3, cooldown=5,
            route_confirmations=rc, route_confidence=.95)
        for h, a, rc in itertools.product((14., 28., 56., 112.), (1.5, 2.5, 4.), (3, 5))]
    candidates = []
    for config in grid:
        fit = run_profile(view, config, 'dev_fit', args.detector_runs)
        candidates.append(dict(config=config, **score(fit)))
    chosen = min(candidates, key=lambda r: (not r['qualified'], r['missed'], r['sham_alarms'],
        r['extra'], r['p95_delay'], -r['config']['threshold'], -r['config']['allowance']))
    checked = score(run_profile(view, chosen['config'], 'dev_check', args.detector_runs))
    selected = dict(chosen, pilot_n=16, qualified=bool(chosen['qualified'] and checked['qualified']))
    result = dict(version='89-fresh-pilot-DEV', protocol=protocol, features=view.features,
        selected=[selected], candidates=candidates, independent_check=checked,
        unqualified_policy='Report not-started; never select a second candidate from DEV-check or confirmation')
    write(result, path)
    print('V89_DETECTOR', snr, selected, 'DEVcheck', checked, flush=True)
    return result
