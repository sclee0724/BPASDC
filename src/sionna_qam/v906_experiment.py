"""Operating Acc sensitivity. Seed qualification and final decisions stay strict."""

BASE_BETA = 3.2
CASES = {
    'base': (3.2, 3.2),
    'gp28': (2.8, 3.2),
    'confirm28': (3.2, 2.8),
    'both28': (2.8, 2.8),
    'both24': (2.4, 2.4),
}


def add_arguments(parser):
    parser.add_argument('--acc-gp-beta', type=float, default=BASE_BETA,
                        help='Online GP accuracy only. Original: 3.2')
    parser.add_argument('--acc-confirm-beta', type=float, default=BASE_BETA,
                        help='Online physical accuracy certificate only. Original: 3.2')


def validate_betas(args):
    for name in ('acc_gp_beta', 'acc_confirm_beta'):
        if not 2.4 <= getattr(args, name) <= BASE_BETA:
            raise ValueError(f'{name} must be within [2.4, 3.2]')


def operating_jobs(jobs, args):
    for job in jobs:
        if args.acc_gp_beta != BASE_BETA:
            job['candidate'] = dict(job['candidate'], operating_accuracy_beta=args.acc_gp_beta)
        if args.acc_confirm_beta != BASE_BETA:
            job['stability'] = dict(job['stability'], operating_accuracy_beta=args.acc_confirm_beta)
    return jobs
