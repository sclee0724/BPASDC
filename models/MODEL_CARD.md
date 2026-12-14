---
library_name: pytorch
tags:
- image-to-image
- semantic-communication
- slimmable-network
- safe-bayesian-optimization
- sionna
- cifar100
---

# BPASDC

Checkpoints for slimmable image transmission, SafeBO rate selection, and uncoded Sionna experiments on CIFAR-100.

| Folder | Model |
|---|---|
| `initialization` | Initial transceiver for training |
| `base` | Selected slimmable transceiver |
| `classifier` | Frozen CIFAR-100 classifier and evaluation policy |
| `qam` | 16-QAM transceiver and neural demapper |
| `codebook` | Q64/Q128/Q256 transceivers and neural demappers |

Use `python scripts/get_models.py` from the companion GitHub repository to download the checkpoints into the layout expected by the training and evaluation scripts.
