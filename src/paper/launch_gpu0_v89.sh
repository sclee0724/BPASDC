#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
output="${BPASDC_OUTPUT:-runs/v89_online_gpu0}"
dataset="${BPASDC_DATA:-/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz}"
source_run="${BPASDC_SOURCE_RUN:-../v76/runs/v76_cuda_fix_gpu2_seed2026}"
base_run="${BPASDC_BASE_RUN:-../v6/runs/v6_research_awgn_h200_gpu3}"
snrs="${BPASDC_SNRS:-20,15,10}"
runs="${BPASDC_RUNS:-3}"
args=(--gpu 0 --output "$output" --data "$dataset" --source-run "$source_run" --base-run "$base_run" --snrs "$snrs" --runs "$runs")
bash run_h200_v89.sh "${args[@]}" --preflight-only
nohup bash run_h200_v89.sh "${args[@]}" >> v89_gpu0.log 2>&1 &
pid=$!
printf 'V89 online experiment launched on physical GPU 0: PID=%s, log=v89_gpu0.log\n' "$pid"
