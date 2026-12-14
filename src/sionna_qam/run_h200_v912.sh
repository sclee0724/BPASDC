#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -n "${BPASDC_PYTHON:-}" ]]; then
  task_python="$BPASDC_PYTHON"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
  task_python="$CONDA_PREFIX/bin/python"
else
  task_python=python
fi

task_gpu="${BPASDC_GPU:-0}"
args=(--gpu "$task_gpu" --output "${BPASDC_OUTPUT:-runs/v912_sionna_gpu${task_gpu}}")
if [[ -n "${BPASDC_SOURCE_RUN:-}" ]]; then args+=(--source-run "$BPASDC_SOURCE_RUN"); fi
if [[ -n "${BPASDC_BASE_RUN:-}" ]]; then args+=(--base-run "$BPASDC_BASE_RUN"); fi
if [[ -n "${BPASDC_DATA:-}" ]]; then args+=(--data "$BPASDC_DATA"); fi
if [[ -n "${BPASDC_CACHE_ROOT:-}" ]]; then args+=(--cache-root "$BPASDC_CACHE_ROOT"); fi
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$task_python" -u run_v912.py "${args[@]}" "$@"
