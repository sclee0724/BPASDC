# BPASDC

BPASDC combines a slimmable image transceiver with Safe Bayesian Optimization (SafeBO) for rate selection under reconstruction and classification constraints.

[Hugging Face weights](https://huggingface.co/sclee0724/BPASDC/tree/main) · [Experiment figures](figures/) · [한국어](README_KO.md)

## Overview

- **Slimmable transceiver.** The encoder and decoder share weights across operating rates and decoder modes.
- **SafeBO.** The controller searches for a lower feasible rate and compares reset with no-reset after known channel changes.
- **Sionna.** The digital link experiments compare uncoded QAM, neural demapping, and Q64/Q128/Q256 codebooks using PSNR, classification accuracy, and BER.

## Results

**Rate selection under PSNR and accuracy constraints**

![SafeBO progressively explores lower rates](figures/paper/BO_process_awgn20_P35_A78_quality_progress.png)

**Reset and no-reset after an AWGN-to-Rayleigh change**

![Rate and quality after a channel change](figures/paper/shift_snr20_P35_A78_awgn_to_rayleigh.png)

[Transceiver curves](figures/paper/measured_transceiver_awgn20.png) · [QAM comparison](figures/sionna_qam/static_awgn_quality.png) · [Codebook PSNR, accuracy, and BER](figures/sionna_codebook/dense_snr/by_snr/)

## Setup and weights

Install CUDA-enabled PyTorch and TorchVision. From the repository root, install the experiment dependencies and download the checkpoints:

```bash
python -m pip install -r requirements.txt
python scripts/get_models.py
```

The downloader puts the initialization, selected transceivers, and frozen classifier in `artifacts/pretrained/`.

## Run experiments

Point `DATA` to a local CIFAR-100 archive or extracted directory:

```bash
DATA=/path/to/cifar-100-python

python scripts/run.py paper --gpu 0 --data "$DATA"
python scripts/run.py sionna_qam --gpu 0 --data "$DATA"
python scripts/run.py sionna_codebook --gpu 0 --data "$DATA" --snrs 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20
```

To train from the provided initialization or adapt the base transceiver to a Sionna link:

```bash
python scripts/train.py transceiver --gpu 0 --data "$DATA"
python scripts/train.py sionna_qam --gpu 0 --data "$DATA" --run-name qam_training
python scripts/train.py sionna_codebook --gpu 0 --data "$DATA" --run-name codebook_training
```

Training settings are in [configs](configs/). To redraw figures from a local run, use `python scripts/plot.py paper --run-dir runs/paper`.
