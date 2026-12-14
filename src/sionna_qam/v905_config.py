"""Predeclared factorial experiment; no outcome-dependent threshold selection."""
import math


def add_arguments(p):
    p.add_argument('--acc-thresholds', default='75,78,80', help='Percent, compared at every requested SNR; optional 75,77,78,79,80')
    p.add_argument('--psnr-thresholds', default='31', help='Cartesian product with Acc thresholds, in dB')
    p.add_argument('--anchor-profiles', default='P35_A78', help='Additional historical conditions; empty disables')
    p.add_argument('--diagnostic-draws', type=int, default=16, help='Independent paired repeats per diagnostic R; 0 disables posthoc diagnostics')
    p.add_argument('--diagnostic-cs', default='6,7,8,9,10,11,12,14,16,20,24,32,36,48')
    p.add_argument('--diagnostic-modes', default='quality,balanced,slim')
    p.add_argument('--diagnostic-cohorts', default='confirm,tune', help='Development cohorts only; audit is prohibited')
    p.add_argument('--diagnostic-images-per-cohort', type=int, default=0, help='0 = full confirm1000/tune1500; smaller is a labelled subset')
    p.add_argument('--probe-cs', default='8,9,10,11,12', help='Additional noiseless/oracle-CSI/semantic-off ablations at these actual R values')
    p.add_argument('--probe-draws', type=int, default=8, help='First D paired diagnostic draws, <= diagnostic-draws')
    p.add_argument('--probe-images', type=int, default=256, help='Fixed prefix of each development cohort, same images for all ablations')
    p.add_argument('--diagnostic-seed', type=int, default=905026)


def numbers(value, cast=float):
    return [cast(x.strip()) for x in value.split(',') if x.strip()]


def label(p, a):
    return f'P{p:g}_A{a:g}'


def generated_profiles(a):
    return {label(p,t): (float(p),t/100.) for p in numbers(a.psnr_thresholds) for t in numbers(a.acc_thresholds)}


def normalize(a):
    for name,lower,upper in [('acc_thresholds',1,99),('psnr_thresholds',0,60)]:
        vals=numbers(getattr(a,name))
        if not vals or len(set(vals))!=len(vals) or any(not math.isfinite(x) or not lower<=x<=upper for x in vals):
            raise ValueError('Invalid/duplicate '+name)
    if not a.profiles:
        profiles=list(generated_profiles(a))
        for x in a.anchor_profiles.split(','):
            if x and x not in profiles:profiles.append(x)
        a.profiles=','.join(profiles)
    for name in ('diagnostic_cs','probe_cs'):
        vals=numbers(getattr(a,name),int)
        if not vals or len(set(vals))!=len(vals) or any(not 6<=c<=48 for c in vals):raise ValueError('Invalid '+name)
        setattr(a,name,sorted(vals))
    for name,allowed in [('diagnostic_modes',{'quality','balanced','slim'}),('diagnostic_cohorts',{'confirm','tune'})]:
        vals=getattr(a,name).split(',')
        if not vals or len(set(vals))!=len(vals) or set(vals)-allowed:raise ValueError('Invalid '+name+' (audit images prohibited)')
        setattr(a,name,vals)
    if a.diagnostic_draws!=0 and a.diagnostic_draws<2:raise ValueError('Use 0 or at least 2 diagnostic repeats')
    if a.probe_draws<1 or a.diagnostic_draws and a.probe_draws>a.diagnostic_draws:raise ValueError('Probe draws must be <= diagnostic draws')
    if a.probe_images<2 or a.diagnostic_images_per_cohort<0:raise ValueError('Invalid diagnostic image budget')
    if not set(a.probe_cs)<=set(a.diagnostic_cs):raise ValueError('Probe R grid must be a subset of diagnostic R grid')


def sizing(args,jobs):
    cohorts=[min(1000,args.round_images) if k=='confirm' else 1500 for k in args.diagnostic_cohorts]
    if args.diagnostic_images_per_cohort:cohorts=[min(n,args.diagnostic_images_per_cohort) for n in cohorts]
    contexts=2*len(args.snrs)
    rounds=sum(sum(n for n,_ in j['schedule']) for j in jobs)
    return dict(planned_traces=len(jobs),maximum_control_rounds=rounds,
        maximum_control_image_evaluations=rounds*args.round_images,
        note='Excludes seed qualification, initialization, completion and independent audit; infeasible guards skip traces honestly',
        new_diagnostic_image_evaluations=contexts*len(args.diagnostic_modes)*len(args.diagnostic_cs)*args.diagnostic_draws*sum(cohorts),
        mechanism_probe_image_evaluations=contexts*len(args.diagnostic_modes)*len(args.probe_cs)*args.probe_draws*sum(min(n,args.probe_images) for n in cohorts)*5 if args.diagnostic_draws else 0,
        mechanism_counting='4 variants plus one production-forward equivalence check; clean classifier-only baseline extra',
        full_reference_image_evaluations=contexts*len(args.reference_cs)*len(args.reference_modes)*args.reference_draws*args.round_images if args.reference_grid!='none' else 0,
        reference_reuse=args.reuse_reference is not None)
