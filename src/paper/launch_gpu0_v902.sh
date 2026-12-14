#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
args=(--gpu 0 --phase reference
  --reuse-control "${BPASDC_REUSE_CONTROL:-../v901/runs/v901_online_gpu0}"
  --output "${BPASDC_OUTPUT:-runs/v902_measured_gpu0}"
  --data "${BPASDC_DATA:-/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz}"
  --source-run "${BPASDC_SOURCE_RUN:-../v76/runs/v76_cuda_fix_gpu2_seed2026}"
  --base-run "${BPASDC_BASE_RUN:-../v6/runs/v6_research_awgn_h200_gpu3}"
  --snrs "${BPASDC_SNRS:-20,15,10}"
  --reference-grid full --reference-draws "${BPASDC_REFERENCE_DRAWS:-32}"
  --reference-modes quality,balanced,slim --round-images 1000 --batch-size 128)
bash run_h200_v902.sh "${args[@]}" --preflight-only
nohup bash run_h200_v902.sh "${args[@]}" >> v902_gpu0.log 2>&1 &
printf 'V90.2 measured reference launched on GPU 0: PID=%s, log=v902_gpu0.log\n' "$!"
