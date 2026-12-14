#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export BPASDC_PYTHON="${CONDA_PREFIX:?Activate bpasdc_sionna first}/bin/python"
export BPASDC_GPU=0 BPASDC_OUTPUT=runs/v913_padc_gpu0
"$BPASDC_PYTHON" -c 'import sionna; from sionna.phy.channel import AWGN; print("Sionna", sionna.__version__)'

log="v913_snr1to20_gpu0_$(date +%Y%m%d_%H%M%S).log"
nohup bash -c '
  set -euo pipefail
  echo "Waiting for the current V913 run to finish"
  flock "$BPASDC_OUTPUT/.run.lock" true
  echo "Starting transceiver evaluation at 1 through 20 dB"
  exec bash run_h200_v913.sh --stage evaluate --snrs 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20
' > "$log" 2>&1 &
job=$!
printf 'Evaluation PID %s, log %s\n' "$job" "$log"
tail --pid="$job" -n +1 -F "$log"
