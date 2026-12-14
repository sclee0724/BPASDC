"""DEV-only difficulty diagnostics; never passed to a policy as oracle input."""
import math
from lab_data import certificate


PROFILES=[('P35_A78',35.,.78),('P35_A80',35.,.80),('P31_A79',31.,.79),
          ('P31_A75',31.,.75),('P28_A75',28.,.75),('P28_A70',28.,.70)]


def screen(bank,psnr,accuracy,delay=100.):
    threshold=[psnr,accuracy,delay];awgn,ray=bank.contexts
    pre=bank.reference(awgn,threshold,'dev_fit')
    good=[v for v in pre['actions'].values() if v['certified']]
    chosen=min(good,key=lambda v:(v['r'],bank.bank.manifest['timing'][awgn+'/'+v['action']]['processing_ms'],v['action'])) if good else None
    key=chosen['action'] if chosen else bank.guard(threshold)['key']
    before=bank.average(awgn,key,'dev_check');after=bank.average(ray,key,'dev_check')
    a=before['values'].mean(0);b=after['values'].mean(0)
    post=bank.reference(ray,threshold,'dev_check')
    guard=bank.guard(threshold)
    postcert=certificate(after,threshold,3.2)
    gap=post['r_star']-int(key.split('_')[0][1:])/96 if post['r_star'] is not None else None
    loss=float(a[0]-b[0]);acc_loss=100*float(a[1]-b[1])
    meaningful=bool(guard['passed'] and chosen and gap is not None and gap>=2/96-1e-12 and
        not postcert['passed'] and (loss>=2. or acc_loss>=3.))
    return dict(guard_passed=guard['passed'],guard_certificates=guard['certificates'],
        pre_action_from_DEVfit=key,pre_guard_only=chosen is None,
        pre_R=int(key.split('_')[0][1:])/96,post_DEVcheck_Rstar=post['r_star'],rate_gap=gap,
        same_R_psnr_loss=loss,same_R_accuracy_loss_pp=acc_loss,
        same_R_before=[float(v) for v in a],same_R_after=[float(v) for v in b],
        same_R_after_certificate=postcert,meaningful_recoverable_challenge=meaningful,
        heuristic_difficulty=(max(0.,loss)/2+max(0.,acc_loss)/3)*max(1.,max(0.,gap or 0.)/(3/96)),
        roles='Pre-action choice: DEVfit; physical losses/rate gap: DEVcheck; guard: disjoint guard role',
        selection='All predefined SNR/QoS cases run; this ranking is descriptive, not automatic case exclusion')
