"""Actual measurement-only episodes with pending-action/RNG persistence."""
import copy
from pathlib import Path
import numpy as np
from v76_io import read, write, fingerprint
from v76_gp import snapshot, select, certificate_ranking, violation_flags


class Episode:
    def __init__(self, config, calibration, context, folder):
        if not context.get('split') or 'test' in context['split'].lower():
            raise ValueError('Online queries require an explicitly named non-test split')
        self.config, self.cal, self.context = config, calibration, context
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder/'episode_state.json'
        spec = dict(config=config, calibration_hash=fingerprint(calibration), context=context)
        self.digest = fingerprint(spec)
        self.rng = np.random.default_rng(config['seed'])
        if self.path.exists():
            self.state = read(self.path)
            if self.state['fingerprint'] != self.digest:
                raise ValueError('BO settings/model/data changed; use a new output directory')
            self.rng.bit_generator.state = self.state['rng']
        else:
            self.state = dict(spec=spec, fingerprint=self.digest, status='needs_seed',
                observations=[], rows=[], snapshots=[], pending=None, seed_index=0)
            self.save()

    def save(self):
        self.state['rng'] = self.rng.bit_generator.state
        write(self.state, self.path)

    def snap(self):
        return snapshot(self.config,self.cal,self.state['observations'],len(self.state['rows']))

    def measure(self, evaluate, pending):
        m = evaluate(pending['action'],pending['seed'])
        v, s = np.asarray(m['mean']), np.asarray(m['sem'])
        if v.shape!=(3,) or s.shape!=(3,) or not np.isfinite(v).all() or not np.isfinite(s).all() or (s<0).any() or m['n']<2:
            raise ValueError('Invalid measurement values')
        image = m.get('image_statistics',{})
        ids = image.get('ids',[])
        if len(ids)!=m['n'] or len(set(ids))!=len(ids):
            raise ValueError('Unique image count mismatch')
        scores = np.asarray([image.get('psnr',[]),image.get('accuracy',[])],float)
        if scores.shape!=(2,len(ids)) or not np.isfinite(scores).all() or (scores[1]<0).any() or (scores[1]>1).any():
            raise ValueError('Invalid image statistics')
        if not np.allclose(scores.mean(1),v[:2],atol=1e-6,rtol=1e-6):
            raise ValueError('Reported means disagree with actual image scores')
        for key in ('model_digest','classifier','source_cohort','channel','snr_db','latency_scope','split','semantic_refinement_enabled'):
            if m['provenance'].get(key) != self.context.get(key):
                raise ValueError('Measurement context mismatch: '+key)
        return m

    def run(self, evaluate, stop=lambda:False, callback=None):
        seeds = [f'c48_{mode}' for mode in ('quality','balanced','slim')]
        while self.state['status']=='needs_seed' and self.state['seed_index']<len(seeds):
            key = seeds[self.state['seed_index']]
            previous = [o for o in self.state['observations'] if o['source']=='seed' and o['action']==key]
            for repeat in range(len(previous),self.config['seed_repeats']):
                if stop():
                    self.save()
                    raise KeyboardInterrupt('Seed progress saved')
                if self.state['pending'] is None:
                    self.state['pending'] = dict(action=key,seed=int(self.rng.integers(1,2**31-1)),source='seed')
                    self.save()
                pending = self.state['pending']
                m = self.measure(evaluate,pending)
                self.state['observations'].append(dict(action=key,measurement=m,
                    measurement_seed=pending['seed'],source='seed'))
                self.state['pending'] = None
                self.save()
            self.state['seed_index'] += 1
            self.save()
        if self.state['status']=='needs_seed':
            seeded = any(c['passed'] for c in self.snap()['seed_certificates'].values())
            self.state['status'] = 'running' if seeded else 'seed_infeasible'
            self.save()
        while self.state['status']=='running' and len(self.state['rows'])<self.config['rounds']:
            if stop():
                self.save()
                raise KeyboardInterrupt('BO state saved')
            if self.state['pending'] is None:
                before = self.snap()
                index = select(self.config,before,self.state['rows'])
                if index is None:
                    self.state['status'] = 'no_informative_safe_candidate'
                    self.save()
                    break
                self.state['pending'] = dict(index=index,action=before['keys'][index],
                    seed=int(self.rng.integers(1,2**31-1)),snapshot=before,source='online')
                self.save()
            pending = self.state['pending']
            before, index = pending['snapshot'], pending['index']
            measured = self.measure(evaluate,pending)
            self.state['observations'].append(dict(action=pending['action'],measurement=measured,
                measurement_seed=pending['seed'],source='online'))
            after = self.snap()
            raw, confirmed, abort = violation_flags(self.config,measured,self.state['observations'],pending['action'])
            arm = self.config['actions'][index]
            row = dict(round=len(self.state['rows'])+1,action=pending['action'],**arm,
                measurement_seed=pending['seed'],n=measured['n'],
                psnr_db=measured['mean'][0],accuracy=measured['mean'][1],latency_ms=measured['mean'][2],
                predicted=before['mean'][index],predicted_lower=before['lower'][index],
                predicted_upper=before['upper'][index],selected_gp_safe=before['gp_safe'][index],
                selected_measured_seed_safe=before['measured_seed_safe'][index],
                selected_expander=before['expanders'][index],
                safe_count_before=sum(before['safe']),safe_count_after=sum(after['safe']),
                added=[k for k,b,a in zip(after['keys'],before['safe'],after['safe']) if a and not b],
                removed=[k for k,b,a in zip(after['keys'],before['safe'],after['safe']) if b and not a],
                raw_batch_violations=raw,raw_batch_violation=any(raw),
                statistically_confirmed_mean_violations=confirmed,abort_for_safety=abort,
                safety_target=self.config['safety_target'])
            self.state['rows'].append(row)
            self.state['snapshots'].append(before)
            self.state['pending'] = None
            if abort:
                self.state['status'] = 'aborted_batch_violation' if self.config['safety_target']=='batch' else 'aborted_mean_infeasibility_evidence'
            self.save()
            if callback:
                callback(copy.deepcopy(row))
        if self.state['status']=='running':
            self.state['status'] = 'round_budget_reached'
            self.save()
        snap = self.snap()
        ranks = certificate_ranking(self.config,snap,self.config['certificate_images'],self.config['certificate_sigma'])
        chosen = next((r['action'] for r in ranks if r['eligible']),None)
        if self.state['status'].startswith('aborted') or self.state['status']=='seed_infeasible':
            chosen = None
        summary = dict(status=self.state['status'],rounds=len(self.state['rows']),
            unique_actions=len({r['action'] for r in self.state['rows']}),
            initial_safe_count=self.state['snapshots'][0]['safe'].count(True) if self.state['snapshots'] else sum(snap['safe']),
            final_safe_count=sum(snap['safe']),gp_proposal=chosen,
            raw_batch_violation_count=sum(r['raw_batch_violation'] for r in self.state['rows']),
            statistically_confirmed_mean_violation_count=sum(any(r['statistically_confirmed_mean_violations']) for r in self.state['rows']),
            safety_target=self.config['safety_target'],thresholds=self.config['thresholds'],
            guarantee=snap['guarantee'])
        write(summary,self.folder/'summary.json')
        write(snap,self.folder/'final_posterior.json')
        write(ranks,self.folder/'recommendation_ranking.json')
        return summary
