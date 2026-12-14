"""Same frozen neural channel, without exposing CQI to the rate controller."""
from v89_online import NeuralBackend, AnalyticBackend, qualify_seeds, average_samples
from v89_online import OnlineView as PreviousOnlineView


class OnlineView(PreviousOnlineView):
    def __init__(self, backend, snr, job, guards):
        super().__init__(backend, snr, job, guards, {})

    def get(self, context, key, index, run, role, pilot_n=0):
        if role != 'confirm': raise ValueError('Only current online confirmation images are policy observations')
        tag = self.pair + [role, int(index)]
        sample = self.backend.measure(context, key, role, self.roles[role], tag,
            meta=dict(method=self.job['method'], scenario=self.job['scenario'], replicate=self.job['replicate'],
                logical_round=index+1, purpose='seed_warmup' if index < 0 else 'online_control'))
        # Pilots remain inside the trained MMSE receiver. No pilot-derived
        # channel classifier, CUSUM, threshold, or change alarm enters SafeBO.
        sample.pop('cqi', None); sample['telemetry'] = None
        if index >= 0:
            self.query_records[index+1] = {k: sample[k] for k in
                ('randomness_seed','randomness_key','neural_forward_calls','neural_images','measurement_wall_seconds')}
        if index >= 0 and (index == 0 or (index+1) % self.backend.args.log_every == 0):
            print('V90_ONLINE_QUERY', dict(method=self.job['method'],scenario=self.job['scenario'],
                replicate=self.job['replicate'],round=index+1,context=context,action=key,
                psnr=float(sample['values'][:,0].mean()),accuracy=float(sample['values'][:,1].mean()),
                neural_images=sample['neural_images'],model_calls=sample['neural_forward_calls'],
                forward_seconds=sample['measurement_wall_seconds'],noise_seed=sample['randomness_seed']),flush=True)
        return sample
