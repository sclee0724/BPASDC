"""Immutable protocols and fixed-nominal-SNR channel-type schedules."""
import csv
import json
from pathlib import Path
from v76_io import read, write, file_sha, fingerprint


def channel_context(name):
    for channel in ('awgn', 'rayleigh'):
        if name.startswith(channel):
            return channel, float(name[len(channel):])
    raise ValueError('Expected awgn20/rayleigh20-style measured contexts')


def pair_for_snr(snr):
    if not -10 <= snr <= 30:
        raise ValueError('Nominal SNR must be within [-10,30] dB')
    return (f'awgn{snr:g}', f'rayleigh{snr:g}')


def validate_schedule(schedule, nominal_snr):
    if not schedule or any(int(n) != n or n < 1 for n, _ in schedule):
        raise ValueError('Positive integer segment lengths required')
    for _, context in schedule:
        channel, snr = channel_context(context)
        if snr != nominal_snr:
            raise ValueError('SNR change forbidden in this channel-type-only study')
    return schedule


def schedules(snr, pre=60, post=100, return_rounds=60, development=False):
    a, r = pair_for_snr(snr)
    n = pre + post
    result = [('stationary_awgn', [(n, a)]), ('stationary_rayleigh', [(n, r)]),
              ('awgn_to_rayleigh', [(pre, a), (post, r)])]
    if not development:
        result.append(('channel_roundtrip', [(pre, a), (post, r), (return_rounds, a)]))
    for _, schedule in result:
        validate_schedule(schedule, snr)
    return result


def context_at(schedule, index):
    for n, context in schedule:
        if index < n:
            return context
        index -= n
    raise IndexError(index)


def changes(schedule):
    out = []; clock = 0; previous = schedule[0][1]
    for n, context in schedule:
        if context != previous:
            out.append(clock + 1)
        clock += n; previous = context
    return out


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if fingerprint(read(path)) != fingerprint(value):
            raise ValueError('Protocol changed; use a new --output: ' + str(path))
    else:
        write(value, path)


def code_hashes():
    root = Path(__file__).parent
    return {p.relative_to(root).as_posix():file_sha(p)
            for p in sorted(root.rglob('*.py')) if 'tests' not in p.relative_to(root).parts
            and 'runs' not in p.relative_to(root).parts and '__pycache__' not in p.parts}


def csvout(values, path):
    values = list(values)
    if not values:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.csv.tmp')
    fields = list(dict.fromkeys(k for value in values for k in value))
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for value in values:
            writer.writerow({k:json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (list, dict, tuple)) else v for k,v in value.items()})
    temp.replace(path)


def qos_values(text, delay):
    values = []
    for term in text.split(','):
        p, a = map(float, term.split(':'))
        if not 0 < p < 60 or not 0 < a < 1 or delay <= 0:
            raise ValueError('Invalid QoS thresholds')
        if [p,a,delay] in values:
            raise ValueError('Duplicate QoS')
        values.append([p,a,delay])
    return values


def candidates(budget='research'):
    """30 declared configurations; no final-audit-driven hyperparameter choice."""
    lengths = (.12,.22,.35)
    regularity = (60.,105.,180.)
    if budget == 'smoke':
        lengths = (.22,); regularity = (105.,)
    out = []
    for prior in ('cold','paired'):
        for length in lengths:
            for fraction in ((.35,.7) if budget != 'smoke' else (.7,)):
                out.append(dict(name=f'{prior}_fantasy_l{length:g}_e{fraction:g}', prior=prior,
                    length=length, acquisition='frontier', explore_fraction=fraction, lipschitz=None))
            for lip in regularity:
                out.append(dict(name=f'{prior}_lipschitz_l{length:g}_L{lip:g}', prior=prior,
                    length=length, acquisition='lipschitz', explore_fraction=1., lipschitz=lip))
    return out


def gp_profile(candidate):
    return dict(candidate, beta=3.2, rho=0., kernel='matern', latency_weight=0.,
                offset_std=[0.,0.,0.] if candidate['prior']=='cold' else [3.,.06,1.])
