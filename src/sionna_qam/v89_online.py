"""Fresh physical channel + frozen neural inference for every executed query.

Only image tensors and model weights are retained. No encoder features,
reconstructions, QoS cells, channel draws, or policy observations are cached.
"""
from pathlib import Path
import collections
import json
import math
import time
import uuid
import numpy as np
from lab_gp import domain, cold_prior
from lab_bank import roles_for_ids
from lab_data import certificate, digest
from v76_io import read, write, file_sha
from v80_common import pair_for_snr, channel_context


def seed_for(value):
    return int(digest(['v89-fresh-physical', value])[:16], 16) % (2**63 - 1)


def pilot_packets(snr, channel, n, seed, pilots=16):
    """Pilot-only physical calibration, matching receive_with_pilots algebra."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, 1, 2)) / math.sqrt(2)
    if channel == 'awgn': h[:] = [1., 0.]
    pn = rng.normal(size=(n, pilots, 2))
    received = h + pn * math.sqrt(10**(-snr / 10) / 2)
    estimate = received.mean(1)
    variance = ((received - estimate[:, None])**2).sum(-1).mean(1) * pilots / (pilots - 1)
    return np.clip(10 * np.log10(np.maximum(1e-8, (estimate**2).sum(-1)) / np.maximum(1e-8, variance)), -40, 40)


def average_samples(samples):
    if not samples or any(s['ids'] != samples[0]['ids'] for s in samples):
        raise ValueError('Matched unique image panels required')
    return dict(samples[0], values=np.mean([s['values'] for s in samples], 0),
        latency=float(np.mean([s['latency'] for s in samples])),
        latency_sem=float(max(s['latency_sem'] for s in samples)))


class Ledger:
    def __init__(self, output):
        self.output = Path(output); self.output.mkdir(parents=True, exist_ok=True)
        self.session = uuid.uuid4().hex
        self.path = self.output / 'physical_queries.jsonl'
        self.queries = 0; self.images = 0; self.model_calls = 0

    def record(self, value):
        self.queries += 1; self.images += value['images']; self.model_calls += value['model_forward_calls']
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(execution_session=self.session, physical_call=self.queries, **value), allow_nan=False) + '\n')


class NeuralBackend:
    kind = 'fresh_online_frozen_neural_inference'

    def __init__(self, args):
        from v88_neural import load_frozen, heldout_tensors
        self.args = args
        if args.cpu_neural_smoke: self.kind = 'random_untrained_CPU_neural_smoke_ONLY'
        self.core, self.model, self.classifier, self.cfg, self.hardware, self.provenance = load_frozen(args)
        import torch
        self.torch = torch; self.selected = self.core.model_digest(self.model)
        self.classifier_digest = self.core.model_digest(self.classifier)
        if not args.cpu_neural_smoke:
            if self.core.DEVICE.type != 'cuda' or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('Research inference requires exactly one visible CUDA GPU; CPU fallback is disabled')
            if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
                raise RuntimeError('Selected GPU does not support the requested BF16 inference')
        if not args.cpu_neural_smoke and self.model.receiver != 'pilot_mmse':
            raise ValueError('V89 detector requires the frozen pilot-MMSE receiver; do not switch receiver without retraining')
        data = self.core.get_data(self.cfg)
        self.x, self.y, self.ids = heldout_tensors(self.core, data, self.core.DEVICE)
        self.roles = (dict(guard=list(range(min(16, len(self.ids))))) if args.cpu_neural_smoke
            else roles_for_ids(self.ids, self.cfg.seed))
        self.ledger = Ledger(args.output)

    def measure(self, context, key, role, indices, tag, meta=None):
        """Always call encoder, physical channel, decoder and classifier."""
        torch = self.torch; core = self.core
        channel, snr = channel_context(context)
        c = int(key.split('_')[0][1:]); mode = key.split('_')[1]
        ix = torch.tensor(indices, dtype=torch.long, device=core.DEVICE)
        x = self.x.index_select(0, ix); labels = self.y.index_select(0, ix)
        # Excludes selected action/method. Paired controllers see identical
        # full-width randomness at the same logical round, even for different R.
        seed = seed_for(tag); begin = time.monotonic(); calls = 0
        times = []; psnr = []; correct = []
        with torch.inference_mode(), self.model.budget(mode):
            noise, h, pn = core.radio_draws(len(x), 48, core.DEVICE, seed, self.model.pilot_symbols)
            from v88_neural import pilot_cqi
            cqis = pilot_cqi(torch, h, pn, snr, channel).cpu().numpy().astype(float)
            singles = min(self.args.latency_samples, len(x))
            slices = [(i, i + 1) for i in range(singles)]
            slices += [(i, min(len(x), i + self.args.batch_size)) for i in range(singles, len(x), self.args.batch_size)]
            for lo, hi in slices:
                first = self.core.DEVICE.type == 'cuda' and hi - lo == 1
                if first:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                cpu_begin = time.monotonic()
                with core.v5_amp(self.cfg):
                    image = self.model(x[lo:hi], c, snr, channel,
                        noise[lo:hi, :32*c].contiguous(), h[lo:hi], pn[lo:hi]).float()
                calls += 1
                if first:
                    end.record(); end.synchronize(); times.append(float(start.elapsed_time(end)))
                elif hi - lo == 1:
                    times.append(1000 * (time.monotonic() - cpu_begin))
                psnr.extend(core.psnr_each(x[lo:hi], image).cpu().tolist())
                with torch.autocast(core.DEVICE.type, enabled=False):
                    prediction = self.classifier(image.float()).argmax(1)
                correct.extend((prediction == labels[lo:hi]).to(torch.uint8).cpu().tolist())
        values = np.c_[psnr, correct].astype(float)
        if values.shape != (len(indices), 2) or not np.isfinite(values).all():
            raise ValueError('Invalid actual neural measurement')
        ids = tuple(self.ids[i] for i in indices)
        token = digest([self.selected, context, key, role, ids, tag])
        latency = float(np.mean(times))
        sem = max(.01, float(np.std(times, ddof=1) / math.sqrt(len(times)))) if len(times) > 1 else .01
        elapsed = time.monotonic() - begin
        detail = dict(source_kind=self.kind, context=context, action=key, role=role, images=len(ids),
            model_forward_calls=calls, randomness_seed=seed, randomness_key=digest(tag),
            logical_tag=tag, token=token, wall_seconds=elapsed, processing_ms=latency,
            latency_samples=len(times), mean_psnr=float(values[:, 0].mean()), mean_accuracy=float(values[:, 1].mean()),
            **(meta or {}))
        self.ledger.record(detail)
        return dict(action=key, ids=ids, values=values, latency=latency, latency_sem=sem,
            token=token, cqi=cqis, randomness_seed=seed, randomness_key=digest(tag),
            neural_forward_calls=calls, neural_images=len(ids), measurement_wall_seconds=elapsed)

    def verify_frozen(self):
        if self.core.model_digest(self.model) != self.selected:
            raise ValueError('Inference changed transceiver weights')
        if self.core.model_digest(self.classifier) != self.classifier_digest:
            raise ValueError('Inference changed frozen classifier weights/buffers')
        if not self.args.cpu_neural_smoke:
            for name, sha in self.provenance['files'].items():
                if file_sha(name) != sha: raise ValueError('Source checkpoint/config changed: ' + name)
        return dict(model_unchanged=True, training_performed=False)


class AnalyticBackend:
    """Explicit test fixture only. Never a research fallback."""
    kind = 'analytic_fresh_channel_fixture_NOT_NEURAL'

    def __init__(self, args):
        self.args = args; self.ids = ['analytic:' + str(i) for i in range(5000)]
        self.roles = roles_for_ids(self.ids); self.selected = 'analytic-only-untrained'
        self.hardware = dict(device='CPU analytic fixture', physical_index=None)
        self.provenance = dict(analytic=True, research_results=False)
        self.ledger = Ledger(args.output)

    def measure(self, context, key, role, indices, tag, meta=None):
        channel, snr = channel_context(context); seed = seed_for(tag)
        c = int(key.split('_')[0][1:]); mode = key.split('_')[1]
        loss = dict(quality=0., balanced=.2, slim=.8)[mode]; ray = channel == 'rayleigh'
        rng = np.random.default_rng(seed); n = len(indices)
        difficulty = np.random.default_rng(189).normal(size=5000)[indices]
        mean = 27 + .28*c - .12*(20-snr) - ray*(2 + .10*(20-snr)) - loss
        prob = np.clip(.70 + .0035*c - .002*(20-snr) - ray*(.025 + .002*(20-snr)) - .007*loss, .01, .99)
        values = np.c_[mean + .5*difficulty + rng.normal(0, .18, n), rng.random(n) < prob]
        ids = tuple(self.ids[i] for i in indices); token = digest([context, key, role, ids, tag])
        cqis = pilot_packets(snr, channel, n, seed)
        self.ledger.record(dict(source_kind=self.kind, context=context, action=key, role=role, images=n,
            model_forward_calls=0, randomness_seed=seed, randomness_key=digest(tag), token=token,
            wall_seconds=0., processing_ms=9., logical_tag=tag, **(meta or {})))
        return dict(action=key, ids=ids, values=values.astype(float), latency=9., latency_sem=.02,
            token=token, cqi=cqis, randomness_seed=seed, randomness_key=digest(tag), neural_forward_calls=0,
            neural_images=0, measurement_wall_seconds=0.)

    def verify_frozen(self): return dict(analytic_fixture=True, neural_training=False)


class OnlineView:
    """The unchanged V87 controller's observation API, backed by live inference."""
    def __init__(self, backend, snr, job, guard_samples, features):
        self.backend = backend; self.selected = backend.selected; self.kind = backend.kind
        self.contexts = list(pair_for_snr(snr)); self.actions = domain(); self.ids = backend.ids
        self.roles = {k: list(v) for k, v in backend.roles.items()}
        self.roles['confirm'] = self.roles['confirm'][:backend.args.round_images]
        self.draws = sum(n for n, c in job['schedule']) + 10  # query budget, never a cached draw count
        self.job = job; self.guard_samples = guard_samples; self.features = features
        self.query_records = {}; self.audit_reads = 0
        self.pair = ['online-confirm', backend.args.seed, snr, job['profile'], job['scenario'], job['replicate']]

    def prior(self, context, kind):
        if kind != 'cold': raise ValueError('Online experiments use the same predeclared cold GP for both methods')
        return cold_prior(self.actions)

    def guard(self, thresholds):
        contexts = list(dict.fromkeys(c for n, c in self.job['schedule']))
        certificates = {}; keys = []
        for mode in ('quality', 'balanced', 'slim'):
            key = 'c48_' + mode
            cc = [dict(context=ctx, **certificate(self.guard_samples[ctx][key], thresholds, 3.2)) for ctx in contexts]
            certificates[key] = cc
            if all(c['passed'] for c in cc): keys.append(key)
        return dict(passed='c48_quality' in keys, key='c48_quality', keys=keys, certificates=certificates,
            scope='Fresh prequalification of max-R seeds over declared scenario envelope; no change-time input')

    def pilot_features(self): return self.features

    def get(self, context, key, index, run, role, pilot_n=16):
        if role != 'confirm': raise ValueError('Online policy may read only its own confirmation cohort')
        tag = self.pair + [role, int(index)]
        sample = self.backend.measure(context, key, role, self.roles[role], tag,
            meta=dict(method=self.job['method'], scenario=self.job['scenario'], replicate=self.job['replicate'],
                logical_round=index + 1, purpose='seed_warmup' if index < 0 else 'online_control'))
        q = np.asarray(sample.pop('cqi'))
        n = min(pilot_n, len(q))
        if n < 2: raise ValueError('At least two received packet CQIs required')
        ix = np.sort(np.random.default_rng(seed_for(tag + ['CQI subset'])).choice(len(q), n, replace=False))
        sample.update(telemetry=np.array([q[ix].mean(), q[ix].std(ddof=1)]), pilot_images_observed=n,
            pilot_evidence_token=digest([sample['randomness_key'], ix.tolist(), q[ix].tolist()]))
        if index >= 0: self.query_records[index + 1] = {k: sample[k] for k in
            ('randomness_seed', 'randomness_key', 'neural_forward_calls', 'neural_images', 'measurement_wall_seconds')}
        if index >= 0 and (index == 0 or (index + 1) % self.backend.args.log_every == 0):
            print('V89_ONLINE_QUERY', dict(method=self.job['method'], scenario=self.job['scenario'],
                replicate=self.job['replicate'], round=index + 1, context=context, action=key,
                psnr=float(sample['values'][:, 0].mean()), accuracy=float(sample['values'][:, 1].mean()),
                neural_images=sample['neural_images'], model_calls=sample['neural_forward_calls'],
                forward_seconds=sample['measurement_wall_seconds'], noise_seed=sample['randomness_seed']), flush=True)
        return sample

    def reference(self, context, thresholds, role):
        # Called by legacy scoring code. It returns no hidden measured response.
        return dict(r_star=None, actions={a['key']: dict(feasible=None, certified=False) for a in self.actions},
            scope='Unavailable during online decisions. Optional reference measured only AFTER all traces.')

    def audit(self, context, key, thresholds):
        self.audit_reads += 1
        samples = [self.backend.measure(context, key, 'audit', self.roles['audit'],
            self.pair + ['audit', d], meta=dict(method=self.job['method'], purpose='final_audit'))
            for d in range(self.backend.args.audit_draws)]
        return certificate(average_samples(samples), thresholds, 3.2)


def encode_sample(sample):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sample.items()}


def decode_sample(sample):
    return dict(sample, ids=tuple(sample['ids']), values=np.asarray(sample['values'], float))


def qualify_seeds(backend, snr, path):
    """Only max-R seeds are measured before control. No lower-R score table."""
    path = Path(path)
    if path.exists():
        saved = read(path)
        if saved['model_digest'] != backend.selected: raise ValueError('Guard model changed')
        return {ctx: {k: decode_sample(s) for k, s in arms.items()} for ctx, arms in saved['samples'].items()}
    result = {}
    for ctx in pair_for_snr(snr):
        result[ctx] = {}
        for mode in ('quality', 'balanced', 'slim'):
            key = 'c48_' + mode
            panels = [backend.measure(ctx, key, 'guard', backend.roles['guard'],
                ['guard', backend.args.seed, snr, ctx, d], meta=dict(purpose='max_R_prequalification'))
                for d in range(backend.args.guard_draws)]
            result[ctx][key] = average_samples(panels)
            print('V89_GUARD', ctx, key, 'mean', result[ctx][key]['values'].mean(0).tolist(), flush=True)
    write(dict(model_digest=backend.selected, samples={ctx: {k: encode_sample(s) for k, s in arms.items()}
        for ctx, arms in result.items()}, only_max_R_measured=True), path)
    return result
