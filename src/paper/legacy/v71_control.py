"""Soft repeat budgets and observed uncertainty-plateau stopping."""
import numpy as np
from v7_gp import ImageAwareEpisode
from v7_control import controller_studies as base_studies


class BudgetAwareEpisode(ImageAwareEpisode):
    def __init__(self, config, context, evaluator, output_dir, population_floor=(.05, .01, .02), max_queries=6):
        context = dict(context, decision_policy='v71_soft_repeat_budget_plateau10')
        super().__init__(config, context, evaluator, output_dir, population_floor, max_queries)
        self.plateau_evidence = None

    def decide(self):
        snap = self.posterior_snapshot()
        safe = np.asarray(snap['safe'])
        if not safe.any():
            return None, 'no_gp_certified_safe_action', snap
        if self.state['recovery_required']:
            index = self.config.keys.index(self.state['seed_action'])
            return (index, 'recover_at_verified_seed', snap) if safe[index] else (None, 'recovery_seed_uncertified', snap)
        candidates = safe & (np.asarray(snap['expanders']) | np.asarray(snap['potential_minimizers']))
        counts = np.array([sum(r['action'] == key for r in self.state['rows']) for key in self.config.keys])
        under_soft_budget = candidates & (counts < self.max_queries)
        indices = np.flatnonzero(under_soft_budget if under_soft_budget.any() else candidates)
        if not len(indices):
            return None, 'no_certified_candidate', snap
        index = max(indices, key=lambda j: (snap['normalized_width'][j]/np.sqrt(1+counts[j]),
            snap['possible_expansions'][j], -snap['cost_lower'][j]))
        recent = self.state['rows'][-10:]
        if len(recent) == 10 and len({r['action'] for r in recent}) == 1 and all(
                not r['newly_safe_actions'] and not r['removed_safe_actions'] for r in recent):
            action = recent[-1]['action']
            unique = next((r['measurement']['n'] for r in self.gp.last_aggregated if r['action'] == action), 0)
            pool = self.context.get('pool_images')
            frontier = min((i for i, v in enumerate(safe) if v), default=0)
            neighborhood = sorted(set(np.flatnonzero(safe).tolist()+[max(0, frontier-1)]))
            before = self.state['snapshots'][-10]
            if 'gp_variance' in before:
                scale2 = np.asarray(self.config.output_scale)**2
                old = float((np.asarray(before['gp_variance'])[neighborhood]/scale2).sum())
                current = float((np.asarray(snap['gp_variance'])[neighborhood]/scale2).sum())
                reduction = max(0., old-current)/max(old, 1e-12)
                self.plateau_evidence = dict(recent_identical_queries=10, unique_images=unique,
                    image_pool=pool, relative_gp_variance_reduction=reduction)
                self.state['v71_plateau_evidence'] = self.plateau_evidence
                if (pool and unique >= .99*pool and reduction < .001
                        and self.config.keys[index] == action):
                    return None, 'image_pool_saturated_posterior_plateau', snap
        reason = ('safe_query_beyond_soft_repeat_budget' if counts[index] >= self.max_queries
                  else 'safe_expander_image_aware' if snap['expanders'][index] else 'safe_minimizer_image_aware')
        return int(index), reason, snap

    def summary(self):
        result = super().summary()
        result.update(repeat_budget_policy='soft preference; a sixth query never by itself terminates the episode',
            plateau_evidence=self.state.get('v71_plateau_evidence', self.plateau_evidence),
            global_optimum_claim=False)
        return result


def controller_studies(model, classifier, data, cfg, args, fingerprint):
    return base_studies(model, classifier, data, cfg, args, fingerprint, episode_class=BudgetAwareEpisode)
