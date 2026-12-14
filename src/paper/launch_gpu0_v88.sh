#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
bank="${BPASDC_BANK:-../v77/runs/v77_gpu2/measurement_bank}"
output="${BPASDC_OUTPUT:-runs/v88_stress_gpu0}"
dataset="${BPASDC_DATA:-/home1/irteam/datasets/cifar-100/cifar-100-python.tar.gz}"
snrs="${BPASDC_SNRS:-20,15,10}"
args=(--gpu 0 --bank "$bank" --output "$output" --data "$dataset" --snrs "$snrs")
bash run_h200_v88.sh "${args[@]}" --preflight-only
nohup bash run_h200_v88.sh "${args[@]}" >> v88_gpu0.log 2>&1 &
pid=$!
printf 'V88 launched on measurement GPU 0: PID=%s, log=v88_gpu0.log\n' "$pid"
