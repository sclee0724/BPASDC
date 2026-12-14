# 🧠 Bayesian Predictive and Adaptive Safe Deep Coding (BPASDC)

This repository accompanies our paper in **IEEE Transactions on Wireless Communications**.

> **Bayesian Predictive and Adaptive Safe Deep Coding in Semantic Communications**\
> *IEEE Transactions on Wireless Communications, 2026*\
> [DOI: 10.1109/TWC.2026.3760008](https://doi.org/10.1109/TWC.2026.3760008)

[한국어](README_KO.md)

## 🔧 Overview

BPASDC adapts how much information an image transceiver sends and how much computation it uses as wireless channel conditions change.

- **Slimmable DeepSC transceiver.** A shared encoder and decoder support several transmission rates and network widths. The receiver reconstructs the image, which is also used for classification.
- **Bayesian performance prediction and safe rate control.** Gaussian process predictions quantify uncertainty in reconstruction quality, classification accuracy, and latency. The SafeBO controller uses those predictions to search for the lowest feasible rate and updates the predictor with new measurements.

The image reconstruction and classification experiments use [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html).

---

## 📂 Implementations

- [**Slimmable transceiver training**](src/training) · Train the shared encoder and decoder from the supplied initialization.
- [**SafeBO rate control**](src/paper) · Run rate selection and compare reset with no-reset under stationary and changing channels.
- [**Sionna QAM**](src/sionna_qam) · Evaluate an uncoded 16-QAM link with an APP demapper or a neural demapper.
- [**Sionna codebooks**](src/sionna_codebook) · Train and evaluate Q64, Q128, and Q256 links that quantize transmitted latents to a finite set of complex symbols.

## 📡 Sionna Extensions

The Sionna extensions connect the BPASDC transceiver to an uncoded digital physical layer. The link design follows the [Sionna End-to-End Autoencoder tutorial](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Autoencoder.html).

The implementations support fixed QAM and trainable complex codebooks, neural soft demapping, and transceiver adaptation. Both link families can be evaluated over AWGN and slow Rayleigh fading at configurable Es/N0 levels.

## 🤗 Pretrained Models

[**Download BPASDC checkpoints on Hugging Face**](https://huggingface.co/sclee0724/BPASDC/tree/main)

The model repository contains the training initialization, the selected slimmable transceiver, the frozen CIFAR-100 classifier, and the QAM and codebook checkpoints. Run `python scripts/get_models.py` from this repository to download them into `artifacts/pretrained/`.

<details>
<summary><strong>Installation and experiment commands</strong></summary>

With CUDA-enabled PyTorch and TorchVision installed, run the following from the repository root. Set `DATA` to the CIFAR-100 archive or extracted directory.

```bash
python -m pip install -r requirements.txt
python scripts/get_models.py

DATA=/path/to/cifar-100-python
python scripts/run.py paper --gpu 0 --data "$DATA"
python scripts/run.py sionna_qam --gpu 0 --data "$DATA"
python scripts/run.py sionna_codebook --gpu 0 --data "$DATA"
```

To train the base transceiver or adapt a digital link, use the settings in [`configs/`](configs/).

```bash
python scripts/train.py transceiver --gpu 0 --data "$DATA"
python scripts/train.py sionna_qam --gpu 0 --data "$DATA" --run-name qam_training
python scripts/train.py sionna_codebook --gpu 0 --data "$DATA" --run-name codebook_training
```

</details>

---

## 📁 References

- **SafeOpt.** Safe exploration with Gaussian processes, introduced by Sui et al. at ICML 2015. [Paper](https://proceedings.mlr.press/v37/sui15.html)
- **PADC.** Predictive and Adaptive Deep Coding for wireless image transmission by Zhang et al. [Implementation](https://github.com/wyzhang-ustb/Predictive-and-Adaptive-Deep-Coding-for-Wireless-Image-Transmission-in-Semantic-Communication)
- **Sionna.** The physical-layer simulation library used for the digital link extensions. [Project](https://github.com/NVlabs/sionna)

## 📝 Citation

If you use BPASDC in your research, please cite the paper.

```bibtex
@article{lee2026bpasdc,
  author  = {Lee, Seungchan and Won, Dongwook and Wondmagegn, Ayalneh Bitew
             and Do, Quang Tuan and Do, Tung Son and Oh, Junsuk
             and Kim, Juyoung and Cho, Sungrae},
  title   = {Bayesian Predictive and Adaptive Safe Deep Coding in Semantic Communications},
  journal = {IEEE Transactions on Wireless Communications},
  year    = {2026},
  doi     = {10.1109/TWC.2026.3760008}
}
```
