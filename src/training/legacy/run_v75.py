#!/usr/bin/env python3
"""Physical GPU selection precedes every torch import."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
from device_bootstrap import prepare_server_environment


def parser():
    p=argparse.ArgumentParser(description='V7.5 measured hyperparameter trials, genuine slimmable receiver, calibrated Safe BO')
    p.add_argument('--profile',choices=['research','debug'],default='research')
    p.add_argument('--gpu',default='2');p.add_argument('--expected-gpu',default='H200')
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    for name in ('source-run','base-run','data','cache-root'):p.add_argument('--'+name,type=Path)
    p.add_argument('--run-name');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--phase',choices=['all','pilot','train','control','evaluate'],default='all')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--receiver',choices=['source','paper_blind'],default='source',help='Use a NEW run for the receiver ablation')
    for name,default in [('micro-batch',256),('effective-batch',512),('workers',4),('cpu-threads',8),
        ('pilot-epochs',16),('continue-epochs',144),('promote',2),('width-epochs',128),
        ('validation-images',512),('validation-repeats',2),('validation-every',4),
        ('rates-per-step',2),('crop-padding',0),('log-every',20),
        ('controller-batch',512),('controller-runs',3),('controller-rounds',100),
        ('bo-calibration-images',500),('bo-seed-repeats',2),('bo-calibration-repeats',2),
        ('certification-repeats',3),('max-queries-per-action',6),
        ('latency-warmups',5),('latency-repeats',20),('test-images',10000),('test-repeats',3)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('width-lr',1e-4),('width-task-ratio',.1),('width-teacher-weight',.1),
        ('ema-decay',.995),('checkpoint-minutes',5.),('bo-beta',3.2),('bo-psnr',31.),
        ('bo-accuracy',.79),('diagnostic-accuracy',.77),('bo-delay-ms',100.),
        ('bo-latency-cost-weight',.005),('symbol-rate',1e6)]:p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--trials',default='mse_low,mse_high,log_mix,semantic,log_semantic,decoder_only')
    p.add_argument('--bo-study',choices=['both','fixed','diagnostic'],default='both')
    p.add_argument('--bo-modes',default='slim,balanced,quality');p.add_argument('--bo-snrs',default='15,20')
    p.add_argument('--bo-tag',default='v75_calibrated')
    p.add_argument('--bo-latency-scope',choices=['transceiver_processing','end_to_end'],default='transceiver_processing')
    p.add_argument('--bo-length-scales',default='.06,.12,.22,.35')
    p.add_argument('--bo-amplitudes',default='1,2')
    p.add_argument('--cache-transceiver-gpu',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--cudnn-benchmark',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--no-animation',action='store_true')
    return p


def validate(a):
    if a.profile=='research' and (not a.source_run or not a.base_run):raise ValueError('Pass the original V74 run and V6 classifier run')
    for key in ('micro_batch','effective_batch','cpu_threads','pilot_epochs','continue_epochs','promote','width_epochs',
        'validation_images','validation_repeats','validation_every','rates_per_step','log_every',
        'controller_batch','controller_runs','controller_rounds','bo_calibration_images','bo_seed_repeats',
        'bo_calibration_repeats','certification_repeats','max_queries_per_action','latency_repeats','test_images','test_repeats'):
        if getattr(a,key)<1:raise ValueError('Positive budget required: '+key)
    if a.workers<0 or a.latency_warmups<0 or not 0<=a.crop_padding<=4:raise ValueError('Invalid worker/augmentation budget')
    if a.effective_batch%a.micro_batch or a.micro_batch>a.effective_batch:raise ValueError('Effective batch must be a multiple of micro batch')
    if not 2<=a.validation_images<=1250 or a.controller_batch<2 or a.rates_per_step>4:raise ValueError('Invalid validation/rate budget')
    if a.bo_calibration_images>1000:raise ValueError('Reserve at least 250 gp_cal images for online measurements')
    if min(a.width_lr,a.checkpoint_minutes,a.symbol_rate)<=0 or not 0<a.ema_decay<1:raise ValueError('Invalid training setting')
    if not 0<=a.width_task_ratio<=1 or not 0<=a.width_teacher_weight<=1:raise ValueError('Invalid width loss setting')
    if a.bo_beta<3.2 or not 0<a.diagnostic_accuracy<=a.bo_accuracy<1 or a.bo_delay_ms<=0:raise ValueError('Invalid frozen QoS/confidence')
    if a.bo_seed_repeats<2 or a.latency_repeats<2 or a.bo_latency_cost_weight<0:raise ValueError('Invalid repeat/cost setting')
    for value in (a.run_name,a.bo_tag):
        if value and (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',value) or '..' in value):raise ValueError('Invalid run/tag')
    modes=a.bo_modes.split(',')
    if len(set(modes))!=len(modes) or 'quality' not in modes or any(m not in ('slim','balanced','quality') for m in modes):raise ValueError('Invalid decoder modes')
    for value in a.bo_snrs.split(','):
        if not 0<=float(value)<=20:raise ValueError('Invalid SNR')
    for value in a.bo_length_scales.split(','):
        if not 0<float(value)<=1:raise ValueError('Invalid GP length scale')
    for value in a.bo_amplitudes.split(','):
        if not 1<=float(value)<=8:raise ValueError('GP amplitude may not be reduced below source calibration')
    names=a.trials.split(',')
    allowed={'mse_low','mse_high','log_mix','semantic','log_semantic','decoder_only'}
    if len(names)!=len(set(names)) or not set(names)<=allowed or not names:raise ValueError('Invalid trial names')


def main():
    a=parser().parse_args();validate(a)
    device=prepare_server_environment(a)
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    import bpasdc_v6_engine as core
    from v75_pipeline import run
    torch.set_num_threads(a.cpu_threads)
    signal.signal(signal.SIGINT,core.request_stop);signal.signal(signal.SIGTERM,core.request_stop)
    try:
        result=run(a,device)
        from audit_v75_run import audit
        result['diagnostics_zip']=str(audit(Path(result['root'])))
        print('V75_COMPLETE',json.dumps(result),flush=True)
    except KeyboardInterrupt:
        print('V75_STOPPED: saved completed optimizer update; rerun the same command.',flush=True);return 130
    return 0


if __name__=='__main__':raise SystemExit(main())
