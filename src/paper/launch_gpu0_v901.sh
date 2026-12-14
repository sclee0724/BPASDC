#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
args=(--gpu 0 --output "${BPASDC_OUTPUT:-runs/v901_online_gpu0}" --data "${BPASDC_DATA:-/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz}" --source-run "${BPASDC_SOURCE_RUN:-../v76/runs/v76_cuda_fix_gpu2_seed2026}" --base-run "${BPASDC_BASE_RUN:-../v6/runs/v6_research_awgn_h200_gpu3}" --snrs "${BPASDC_SNRS:-20,15,10}" --runs "${BPASDC_RUNS:-3}")
bash run_h200_v901.sh "${args[@]}" --preflight-only
nohup bash run_h200_v901.sh "${args[@]}" >> v901_gpu0.log 2>&1 &
printf 'V90.1 launched on GPU 0: PID=%s, log=v901_gpu0.log\n' "$!"
