# CNN-VIT-Cifar10

# CIFAR-10 CNN vs. Compact Vision Transformer (Robustness & Efficiency)

Comparative evaluation of convolutional neural networks (CNNs) and a compact Vision Transformer on the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html), covering clean accuracy, macro-F1, training/inference time, corruption robustness, ablation analysis, and attention rollout interpretability.

## Models Evaluated
- **BaselineCNN** (0.62M parameters): Scratch-trained lightweight CNN baseline.
- **ResNet18** (11.18M parameters): Transfer-learning residual network initialized with ImageNet-1K weights (`ResNet18_Weights.IMAGENET1K_V1` via `torchvision`).
- **CompactViT / TinyViT** (1.21M parameters): Scratch-trained compact transformer built with an internal fallback implementation (no `timm` dependency).

## Key Results (3-Seed Mean: 42, 100, 2026)
- **ResNet18:** Highest clean accuracy (80.43% ± 0.45, macro-F1 0.805) and mean corruption accuracy (48.32%), with 756.4 s average training time.
- **BaselineCNN:** Shortest training time (381.53 s) and inference time (7.19 s) with 73.06% ± 1.03 clean accuracy.
- **CompactViT / TinyViT:** Smallest clean-to-corrupted degradation (17.50 pp), but lower clean accuracy (59.92% ± 0.98) and higher training cost (3005.53 s).
- **Ablation (`robust_aug` on BaselineCNN, N = 10,000):** Increases mean corruption accuracy by +13.38 pp (+20.90 pp on blur, +20.68 pp on low resolution) with minor trade-offs on clean (-1.20 pp) and Gaussian noise (-1.44 pp) inputs.

## Dataset, Environment & Transparency
- **Dataset:** CIFAR-10 is loaded locally and is not included in this repository ([official source](https://www.cs.toronto.edu/~kriz/cifar.html)).
- **Environment:** Python 3.13.9, Windows 10, CPU-only (`torch` 2.11.0, `torchvision` 0.27.1+cpu).
- **Authorship:** Experiment, evaluation, and plotting scripts were authored by Gökhan Tayşi without copying third-party training repositories.
