# DMMS-GCN: Dynamic Multi-Stream Multi-Scale Graph Convolutional Networks for Real-Time Martial Arts Action Recognition

[![Paper](https://img.shields.io/badge/Paper-The%20Visual%20Computer-blue)](https://www.springer.com/journal/371)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20641465-blue)](https://doi.org/10.5281/zenodo.20641465)
[![Dataset](https://img.shields.io/badge/Dataset-Figshare-orange)](https://figshare.com/articles/dataset/MA-Pose/30455879)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)

Official implementation of the paper **"Dynamic Multi-Stream Graph Convolutional Networks for Real-Time Martial Arts Action Recognition"**, submitted to *The Visual Computer* (Springer).

> **Note on the archival DOI.** The code in this repository is permanently archived on Zenodo. Replace `10.5281/zenodo.XXXXXXX` above and in the [Citation](#citation) section with the DOI minted for your release once you connect the repository to Zenodo (see [Obtaining a DOI](#obtaining-a-doi-for-this-repository)).

---

## Table of Contents

1. [Overview](#overview)
2. [Key Algorithmic Contributions](#key-algorithmic-contributions)
3. [Repository Structure](#repository-structure)
4. [Dependencies and Requirements](#dependencies-and-requirements)
5. [Installation](#installation)
6. [Datasets](#datasets)
7. [Data Preprocessing Pipeline](#data-preprocessing-pipeline)
8. [Training](#training)
9. [Evaluation](#evaluation)
10. [Ablation Studies](#ablation-studies)
11. [Real-Time Edge Deployment (Raspberry Pi 4B)](#real-time-edge-deployment-raspberry-pi-4b)
12. [Reproducing the Reported Results](#reproducing-the-reported-results)
13. [Obtaining a DOI for this Repository](#obtaining-a-doi-for-this-repository)
14. [Citation](#citation)
15. [License](#license)
16. [Acknowledgments](#acknowledgments)
17. [Contact](#contact)

---

## Overview

Skeleton-based action recognition has become a key technology in sports analysis and training systems. Recognizing **Wushu (martial arts)** actions is particularly challenging because of the diversity of styles and the subtle differences among techniques. This repository provides:

- **DMMS-GCN**, a Dynamic Multi-Stream Multi-Scale Graph Convolutional Network that fuses **joint, bone, and motion** features, learns spatial dependencies through a **dynamic graph** (physical + learnable + input-adaptive topology), and captures diverse motion rhythms with a **multi-scale temporal convolution** module.
- The **MA-Pose dataset**: 433 video clips (≈12,834 s) across 13 martial-arts categories, with 3D skeleton sequences of 33 keypoints extracted via MediaPipe Pose.
- Reference implementations of baselines (**ST-GCN, 2s-AGCN, CTR-GCN**) for fair comparison.
- The complete **real-time edge-deployment pipeline** verified on a Raspberry Pi 4B.

**Headline results.** DMMS-GCN reaches **94.94% Top-1** on MA-Pose (+9.88% over CTR-GCN) and competitive accuracy on **NTU RGB+D 60** (93.1% X-Sub / 96.7% X-View) and **NTU RGB+D 120** (91.6% X-Sub / 94.5% X-View) with only **1.97 M parameters**.

---

## Key Algorithmic Contributions

This section describes the three core modules so that the implementation in `model.py` / `graph.py` can be understood and re-implemented independently.

### 1. Three-Stream Input Module (Joint + Bone + Motion)

For each skeleton sequence the three streams are computed in parallel and concatenated along the channel dimension, giving an input tensor of shape `(N, C=9, T, V=33, M=1)`:

| Stream | Channels | Definition |
| --- | --- | --- |
| **Joint (J)** | 3 | Raw `(x, y, z)` coordinates of each keypoint (static posture). |
| **Bone (B)** | 3 | Coordinate differences `(Δx, Δy, Δz)` between physically connected joint pairs (limb orientation/length). Encodes translational invariance. |
| **Motion (M)** | 3 | Inter-frame displacement `(vx, vy, vz)` of each joint (first-order temporal velocity). The first frame is zero-padded. |

A `BatchNorm` layer over the `(N, T, V, M)` dimensions standardizes each channel before the backbone.

### 2. Dynamic Graph Convolution (D-GC) — `graph.py`

D-GC overcomes the fixed topology of ST-GCN and the globally shared topology of 2s-AGCN by combining three adjacency components:

```
A_total = ReLU(A_phys ⊙ W_edge + A_learn + A_dyn)   (row-normalized)
```

- **`A_phys`** — static physical adjacency from the MediaPipe 33-keypoint skeleton (self-links included).
- **`W_edge`** — trainable per-edge weights that amplify/attenuate physical connections while preserving graph sparsity.
- **`A_learn`** — a fully learnable `V × V` global topology shared across samples (generalizes 2s-AGCN).
- **`A_dyn`** — an **input-adaptive** topology generated per sample. Features are spatio-temporally average-pooled to `g ∈ R^C`, passed through two `1×1` convolutions (`C → C/4 → V×V`), reshaped to `V × V`, and row-wise `softmax`-normalized. Because the softmax is applied per row, `A_dyn` is **asymmetric** (a directed graph), enabling modeling of non-reciprocal joint relationships.

Node features are first linearly projected (`1×1` conv), then propagated by multiplying with `A_total` per frame.

### 3. Multi-Scale Temporal Convolution (MS-TC) — `model.py`

An Inception-style module with three parallel temporal branches using kernel sizes `k ∈ {3, 5, 7}` (padding `⌊k/2⌋`) to capture short/medium/long-term rhythms:

```
Y_branch = Concat[Conv3x1(X), Conv5x1(X), Conv7x1(X)]
Y_out    = ReLU(BN(Conv1x1(Y_branch))) + Ψ(X)
```

The `1×1` fusion convolution maps `3·C′ → C_out`. The residual `Ψ(X)` is an identity mapping unless the channel count changes or temporal downsampling occurs.

### Backbone

10 cascaded **ST-Blocks** (each = D-GC + MS-TC), with temporal downsampling (stride 2) after the 5th and 8th blocks and synchronized channel expansion (64 → 128 → 256), followed by spatio-temporal global pooling and a `1×1` classification head.

---

## Repository Structure

```
DMMS-GCN/
├── README.md                 # This file (English)
├── README_zh.md              # Chinese version
├── LICENSE                   # MIT license
├── CITATION.cff              # Machine-readable citation metadata
├── requirements.txt          # Python dependencies
├── dataset.py                # Build *_keypoints.npy from raw videos, organized by class
├── pose.py                   # MediaPipe Pose keypoint extraction / preprocessing
│
├── DMMS-GCN/                 # Main model (Wushu / MA-Pose)
│   ├── graph.py             #   Adjacency construction (A_phys, A_learn, A_dyn)
│   ├── model.py             #   DMMS-GCN network (ST-Block, D-GC, MS-TC)
│   ├── train.py             #   Training entry point
│   ├── pipeline.py          #   End-to-end data → train → eval pipeline
│   ├── utils.py             #   Helpers (metrics, seeding, logging)
│   └── outputs/             #   Logs, figures, checkpoints, processed data
│
├── DMMS-GCN-ablation/       # Ablation experiments (ST-Block count L = 6/8/10/12)
│   ├── ablation.py
│   ├── ablation2.py
│   ├── data.py / graph.py / model.py / train.py / pipeline.py / utils.py
│   └── outputs/ablation2/
│
├── DMMS-GCN-NTU/            # DMMS-GCN adapted to NTU RGB+D 60
│   └── outputs/processed/   #   *.skeleton.npy + label_map.json
├── DMMS-GCN-NTU120/        # DMMS-GCN adapted to NTU RGB+D 120 (subsets, e.g. S018–S032)
│   └── outputs/processed/
│
├── 2s-AGCN/                # Baseline: two-stream adaptive GCN
├── CTR-GCN/                # Baseline: channel-wise topology refinement GCN
└── st-gcn/                 # Baseline: ST-GCN (incl. two-stream variant)
```

---

## Dependencies and Requirements

### Hardware (tested)

| Role | Specification |
| --- | --- |
| **Training** | 1× NVIDIA RTX 4060 Ti (16 GB VRAM); ~40 min for 80 epochs on MA-Pose |
| **Edge inference** | Raspberry Pi 4B (8 GB RAM) + standard USB camera; CPU-only via TorchScript |

### Software (tested)

| Package | Version |
| --- | --- |
| Python | 3.9 – 3.11 |
| PyTorch | ≥ 2.0 (CUDA 11.8) |
| torchvision | matching the PyTorch build |
| numpy | ≥ 1.23 |
| scipy | ≥ 1.10 |
| scikit-learn | ≥ 1.2 (confusion matrices / metrics) |
| mediapipe | ≥ 0.10 (Pose Landmarker) |
| opencv-python | ≥ 4.7 |
| matplotlib | ≥ 3.6 (figures) |
| tqdm | ≥ 4.64 |
| pyyaml | ≥ 6.0 (configs) |

> The exact versions used in the paper are pinned in [`requirements.txt`](./requirements.txt). On the Raspberry Pi, install the ARM build of PyTorch and `mediapipe`; CUDA is not required for inference.

---

## Installation

```bash
# 1. Clone
git clone https://github.com/309jessi/DDMS-GCN.git
cd DDMS-GCN

# 2. Create an environment (conda or venv)
conda create -n dmms python=3.10 -y
conda activate dmms

# 3. Install PyTorch (choose the build matching your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 4. Install the remaining dependencies
pip install -r requirements.txt
```

---

## Datasets

### MA-Pose (ours)

The MA-Pose dataset (Skel-Struct and Vid-Skel modalities) is publicly available on Figshare:

- **Figshare:** https://figshare.com/articles/dataset/MA-Pose/30455879

It contains **433 clips** across **13 categories** (Boxing, Changquan, Karate, MixedMartialArts, MuayThai, Sanda, ShaolinKungFu, Taekwondo, TaiChi, Tanglangquan, WingChun, Xingyiquan, ZuiQuan).

**Skel-Struct format.** Each sample is a 3D NumPy array of shape `(F, 33, 4)`, where `F` is the number of frames, `33` is the MediaPipe keypoint count, and `4 = (x, y, z, visibility)`. A JSON copy is provided for portability. `x, y` are normalized to `[0, 1]`; `z` is depth relative to the hip center.

> Raw RGB videos are **not** redistributed for privacy/copyright reasons (collected from public platforms under fair use). Only anonymized skeletal data are released.

After downloading, place the processed data as follows (default paths):

```
DMMS-GCN-ablation/outputs/processed/     # MA-Pose (Wushu)
DMMS-GCN-NTU/outputs/processed/          # NTU RGB+D 60
DMMS-GCN-NTU120/outputs/processed/       # NTU RGB+D 120
```

### NTU RGB+D 60 / 120

Obtain from the official ROSE Lab website (registration required):

- https://rose1.ntu.edu.sg/dataset/actionRecognition/

Convert them to `*.skeleton.npy` with `label_map.json` and place them under the corresponding `outputs/processed/` directory.

---

## Data Preprocessing Pipeline

```bash
# 1. Extract 33 MediaPipe Pose keypoints from raw videos
python pose.py --input ./raw_videos --output ./outputs/keypoints

# 2. Organize keypoints into class-labeled *_keypoints.npy arrays and split 8:1:1
python dataset.py --keypoints ./outputs/keypoints --output ./outputs/processed
```

The split uses a **video-level stratified strategy**: classes are balanced across subsets and clips from the same source video never appear in different splits (no data leakage). The final split is 346 train / 44 val / 43 test samples. All sequences are resampled to `T = 150` frames.

---

## Training

### Main model (MA-Pose)

```bash
python DMMS-GCN/train.py \
  --data-root ./DMMS-GCN/outputs/processed \
  --outputs-dir ./DMMS-GCN/outputs
```

### NTU RGB+D 60 / 120

```bash
python DMMS-GCN-NTU/train.py     --data-root ./DMMS-GCN-NTU/outputs/processed
python DMMS-GCN-NTU120/train.py  --data-root ./DMMS-GCN-NTU120/outputs/processed
```

### Default hyperparameters (from the paper)

| Setting | Value |
| --- | --- |
| Optimizer | Adam |
| Base learning rate | 1 × 10⁻³ |
| Weight decay | 3 × 10⁻⁴ |
| Scheduler | Cosine Annealing (T_max = 80) |
| Epochs | 80 |
| Batch size | 32 |
| Loss | Weighted CrossEntropy + label smoothing (ε = 0.05) |
| Sampler | Weighted Random Sampler (class imbalance) |
| Sequence length | T = 150 frames |
| Augmentation | z-axis rotation (±15°), scaling [0.9, 1.1], Gaussian noise, random frame dropping |
| Dropout | 0.25 |

Augmentations are disabled at inference for deterministic evaluation.

---

## Evaluation

We report **Top-1** and **Top-5** accuracy, plus row-normalized **confusion matrices** for fine-grained error analysis.

```bash
python DMMS-GCN/train.py --eval-only --checkpoint ./DMMS-GCN/outputs/best.pth \
  --data-root ./DMMS-GCN/outputs/processed
```

### Results on MA-Pose

| Model | Params (M) | FLOPs (G) | Top-1 (%) | Top-5 (%) |
| --- | --- | --- | --- | --- |
| ST-GCN | 6.22 | 21.57 | 56.32 | 91.95 |
| 2s-AGCN | 3.48 | 12.32 | 82.76 | 98.85 |
| CTR-GCN | 1.46 | 5.32 | 85.06 | 97.70 |
| **DMMS-GCN** | **2.12** | **5.87** | **94.94** | **99.15** |

### Results on NTU RGB+D

| Model | Params (M) | NTU60 X-Sub | NTU60 X-View | NTU120 X-Sub | NTU120 X-View |
| --- | --- | --- | --- | --- | --- |
| **DMMS-GCN** | 1.97 | 93.1 | 96.7 | **91.6** | **94.5** |

---

## Ablation Studies

```bash
# Module ablation (Tri-Stream / D-GC / MS-TC) and depth ablation (L = 6/8/10/12)
python DMMS-GCN-ablation/ablation2.py
```

Outputs are written to `DMMS-GCN-ablation/outputs/ablation2/`. The optimal depth is **10 ST-Blocks** (a bell-shaped accuracy-vs-depth trend; 12 blocks over-smooths/over-fits).

---

## Real-Time Edge Deployment (Raspberry Pi 4B)

```bash
# Optimize the trained model for CPU inference
python DMMS-GCN/pipeline.py --export-torchscript --checkpoint ./DMMS-GCN/outputs/best.pth

# Run the live recognition demo (USB camera + MediaPipe Pose)
python DMMS-GCN/pipeline.py --live --window 150 --stride 30
```

- Sliding window: **150 frames**, stride **30 frames** (≈1 prediction/second).
- MediaPipe Pose runs at ~**10 FPS**; DMMS-GCN inference over 150 frames takes ~**120 ms**.
- End-to-end latency ≈ **1.1–1.3 s**; ~75% CPU utilization. Only abstract skeletal data is processed (privacy-preserving).

---

## Reproducing the Reported Results

1. Install dependencies (`requirements.txt`) and set a fixed random seed (handled in `utils.py`).
2. Download MA-Pose (Figshare) and/or NTU RGB+D (ROSE Lab) and place them in the `outputs/processed/` directories shown above.
3. Run the training commands above (80 epochs each).
4. Evaluate with `--eval-only`; confusion matrices and convergence curves are saved to the relevant `outputs/` folder.

If you encounter discrepancies, please open a GitHub issue with your environment details (`pip freeze`), GPU/driver versions, and the exact command used.

---

## Obtaining a DOI for this Repository

To satisfy the archival-DOI requirement:

1. Sign in to **[Zenodo](https://zenodo.org/)** with your GitHub account.
2. Under **Settings → GitHub**, toggle this repository **ON**.
3. On GitHub, create a tagged **Release** (e.g. `v1.0.0`). Zenodo automatically archives it and mints a DOI.
4. Copy the minted DOI (e.g. `10.5281/zenodo.XXXXXXX`) into the badge at the top of this file, the [Citation](#citation) block, and the manuscript's *Code availability* statement.

---

## Citation

If you use this code or the **MA-Pose** dataset in your research, please cite the following article published in **_The Visual Computer_ (Springer)**:

```bibtex
@article{wang2026dmmsgcn,
  title   = {Dynamic Multi-Stream Graph Convolutional Networks for Real-Time Martial Arts Action Recognition},
  author  = {Wang, Longying and Zhang, Ruijie and Xu, Huiteng and Guo, Shilin},
  journal = {The Visual Computer},
  year    = {2026},
  publisher = {Springer},
  note    = {Source code: https://github.com/309jessi/DMMS-GCN ; Archived: https://doi.org/10.5281/zenodo.20641465},
  doi     = {10.1007/s00371-XXX-XXXXX-X}
}
```

Plain-text:

> Wang, L., Zhang, R., Xu, H., Guo, S. (2026). *Dynamic Multi-Stream Graph Convolutional Networks for Real-Time Martial Arts Action Recognition.* The Visual Computer. Springer.

Please also cite the dataset:

> MA-Pose Dataset. Figshare. https://figshare.com/articles/dataset/MA-Pose/30455879

---

## License

This project is released under the **MIT License** — see [`LICENSE`](./LICENSE). The MA-Pose dataset is distributed under the terms stated on its Figshare page. The NTU RGB+D datasets are subject to the ROSE Lab license and are **not** redistributed here.

---

## Acknowledgments

This work builds upon the open-source implementations of **ST-GCN**, **2s-AGCN**, and **CTR-GCN**, and uses **Google MediaPipe Pose** for keypoint extraction. We thank the ROSE Lab (NTU) for the NTU RGB+D datasets. This research was funded by the Hebei Higher Education Teaching Reform Research and Practice Project (grant number 2022GJJG554).

---

## Contact

- **Corresponding author:** Shilin Guo — rscaicai@163.com
- **Code / dataset issues:** please use the [GitHub Issues](https://github.com/309jessi/DDMS-GCN/issues) page.
