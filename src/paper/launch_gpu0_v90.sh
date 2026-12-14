#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
output="${BPASDC_OUTPUT:-runs/v90_online_gpu0}"
dataset="${BPASDC_DATA:-/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz}"
source_run="${BPASDC_SOURCE_RUN:-../v76/runs/v76_cuda_fix_gpu2_seed2026}"
base_run="${BPASDC_BASE_RUN:-../v6/runs/v6_research_awgn_h200_gpu3}"
args=(--gpu 0 --output "$output" --data "$dataset" --source-run "$source_run" --base-run "$base_run" --snrs "${BPASDC_SNRS:-20,15,10}" --runs "${BPASDC_RUNS:-3}")
bash run_h200_v90.sh "${args[@]}" --preflight-only
nohup bash run_h200_v90.sh "${args[@]}" >> v90_gpu0.log 2>&1 &
printf 'V90 known-change experiment started on GPU 0: PID=%s, log=v90_gpu0.log\n' "$!"
