<div align="center">
  <h1>BPASDC</h1>
  <p><strong>Adaptive Semantic Image Communication</strong></p>
  <p>Slimmable transceivers, Safe Bayesian Optimization, and Sionna links</p>
  <p>
    <a href="https://huggingface.co/sclee0724/BPASDC/tree/main">Model weights</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="README_KO.md">한국어</a>
  </p>
</div>

## Overview

BPASDC reconstructs and classifies images sent over wireless channels. It adapts the transmission rate to meet image quality and classification accuracy targets as channel conditions change.

| Component | Role |
| :--- | :--- |
| **Slimmable transceiver** | Runs the encoder and decoder at different rates and widths using shared weights. |
| **SafeBO controller** | Selects the transmission rate under quality constraints and supports reset and no-reset operation after a known channel change. |
| **Sionna links** | Supports uncoded QAM and finite codebooks with neural demapping. |

## Quick start

With CUDA-enabled PyTorch and TorchVision installed, clone the repository and download the checkpoints.

```bash
git clone https://github.com/sclee0724/BPASDC.git
cd BPASDC
python -m pip install -r requirements.txt
python scripts/get_models.py
```

The download includes the training initialization, classifier, and transceiver checkpoints. They are saved in `artifacts/pretrained/`.

## Run experiments

Set `DATA` to a local CIFAR-100 archive or extracted directory.

```bash
DATA=/path/to/cifar-100-python

python scripts/run.py paper --gpu 0 --data "$DATA"
python scripts/run.py sionna_qam --gpu 0 --data "$DATA"
python scripts/run.py sionna_codebook --gpu 0 --data "$DATA"
```

<details>
<summary><strong>Training and additional options</strong></summary>

```bash
python scripts/train.py transceiver --gpu 0 --data "$DATA"
python scripts/train.py sionna_qam --gpu 0 --data "$DATA" --run-name qam_training
python scripts/train.py sionna_codebook --gpu 0 --data "$DATA" --run-name codebook_training
```

Use `--snrs 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20` with the codebook evaluation for a 1 dB sweep from 1 to 20 dB. Training settings are in [`configs/`](configs/).

</details>
