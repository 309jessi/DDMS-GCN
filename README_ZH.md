# DMMS-GCN：面向实时武术动作识别的动态多流多尺度图卷积网络

[![论文](https://img.shields.io/badge/论文-The%20Visual%20Computer-blue)](https://www.springer.com/journal/371)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-blue)](https://doi.org/10.5281/zenodo.20641465)
[![数据集](https://img.shields.io/badge/数据集-Figshare-orange)](https://figshare.com/articles/dataset/MA-Pose/30455879)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)

论文 **《Dynamic Multi-Stream Graph Convolutional Networks for Real-Time Martial Arts Action Recognition》** 的官方代码实现，投稿期刊为 *The Visual Computer*（Springer）。

> **关于存档 DOI 的说明。** 本仓库代码已在 Zenodo 永久存档。将仓库与 Zenodo 关联并发布版本后（见 [获取仓库 DOI](#获取仓库-doi)），请把上方徽章和 [引用](#引用) 部分中的 `10.5281/zenodo.XXXXXXX` 替换为实际生成的 DOI。

---

## 目录

1. [项目概述](#项目概述)
2. [核心算法贡献](#核心算法贡献)
3. [仓库结构](#仓库结构)
4. [依赖与运行环境](#依赖与运行环境)
5. [安装](#安装)
6. [数据集](#数据集)
7. [数据预处理流程](#数据预处理流程)
8. [模型训练](#模型训练)
9. [模型评估](#模型评估)
10. [消融实验](#消融实验)
11. [实时边缘部署（树莓派 4B）](#实时边缘部署树莓派-4b)
12. [复现论文结果](#复现论文结果)
13. [引用](#引用)
14. [开源许可](#开源许可)
15. [致谢](#致谢)
16. [联系方式](#联系方式)

---

## 项目概述

基于骨架的动作识别已成为体育分析与训练系统中的关键技术。由于武术流派众多、不同技术之间差异细微，**武术动作识别** 极具挑战性。本仓库提供：

- **DMMS-GCN**：动态多流多尺度图卷积网络，融合 **关节、骨骼、运动** 三种特征，通过 **动态图**（物理 + 可学习 + 输入自适应拓扑）学习空间依赖关系，并通过 **多尺度时间卷积** 模块捕获多样的运动节奏。
- **MA-Pose 数据集**：涵盖 13 类武术、共 433 段视频（约 12,834 秒），含 MediaPipe Pose 提取的 33 关键点 3D 骨架序列。
- **基线模型**（**ST-GCN、2s-AGCN、CTR-GCN**）的参考实现，用于公平对比。
- 在树莓派 4B 上验证的完整 **实时边缘部署管线**。

**核心结果。** DMMS-GCN 在 MA-Pose 上达到 **94.94% 的 Top-1 准确率**（较 CTR-GCN 提升 9.88%），在 **NTU RGB+D 60**（X-Sub 93.1% / X-View 96.7%）与 **NTU RGB+D 120**（X-Sub 91.6% / X-View 94.5%）上取得有竞争力的结果，且参数量仅 **1.97 M**。

---

## 核心算法贡献

本节描述三个核心模块，使 `model.py` / `graph.py` 中的实现可被独立理解与复现。

### 1. 三流输入模块（关节 + 骨骼 + 运动）

对每个骨架序列并行计算三个特征流并沿通道维拼接，得到形状为 `(N, C=9, T, V=33, M=1)` 的输入张量：

| 特征流 | 通道数 | 定义 |
| --- | --- | --- |
| **关节流 (J)** | 3 | 每个关键点的原始 `(x, y, z)` 坐标（静态姿态）。 |
| **骨骼流 (B)** | 3 | 物理相连关节对之间的坐标差 `(Δx, Δy, Δz)`（肢体方向/长度），显式建模平移不变性。 |
| **运动流 (M)** | 3 | 每个关节相邻帧的位移 `(vx, vy, vz)`（一阶时间速度），首帧补零。 |

进入主干网络前，先经过对 `(N, T, V, M)` 维度的 `BatchNorm` 对各通道做标准化。

### 2. 动态图卷积 D-GC —— `graph.py`

D-GC 克服了 ST-GCN 的固定拓扑与 2s-AGCN 的全局共享拓扑，组合三种邻接成分：

```
A_total = ReLU(A_phys ⊙ W_edge + A_learn + A_dyn)   （按行归一化）
```

- **`A_phys`**：来自 MediaPipe 33 关键点骨架的静态物理邻接矩阵（含自连接）。
- **`W_edge`**：可训练的逐边权重，在保持图稀疏性的前提下放大/削弱物理连接。
- **`A_learn`**：完全可学习、所有样本共享的 `V × V` 全局拓扑（对 2s-AGCN 的推广）。
- **`A_dyn`**：**输入自适应** 拓扑，逐样本生成。对特征做时空平均池化得到 `g ∈ R^C`，经两层 `1×1` 卷积（`C → C/4 → V×V`），reshape 为 `V × V` 后按行 `softmax` 归一化。由于逐行 softmax，`A_dyn` 是 **非对称的**（有向图），可建模关节间的非互易关系。

节点特征先经 `1×1` 卷积做线性变换，再逐帧与 `A_total` 相乘完成空间传播。

### 3. 多尺度时间卷积 MS-TC —— `model.py`

Inception 风格的多分支模块，三条并行时间分支采用卷积核 `k ∈ {3, 5, 7}`（padding 为 `⌊k/2⌋`），分别捕获短/中/长期节奏：

```
Y_branch = Concat[Conv3x1(X), Conv5x1(X), Conv7x1(X)]
Y_out    = ReLU(BN(Conv1x1(Y_branch))) + Ψ(X)
```

`1×1` 融合卷积将通道从 `3·C′` 映射回 `C_out`。残差 `Ψ(X)`：当通道数变化或发生时间下采样时使用 `1×1` 卷积，否则为恒等映射。

### 主干网络

10 个级联 **ST-Block**（每个 = D-GC + MS-TC），在第 5、8 个 block 后进行时间下采样（stride=2）并同步扩展通道（64 → 128 → 256），随后做时空全局池化与 `1×1` 分类头。

---

## 仓库结构

```
DMMS-GCN/
├── README.md                 # 英文说明
├── README_zh.md              # 本文件（中文）
├── LICENSE                   # MIT 许可证
├── CITATION.cff              # 机器可读的引用元数据
├── requirements.txt          # Python 依赖列表
├── dataset.py                # 由原始视频生成按类别组织的 *_keypoints.npy
├── pose.py                   # MediaPipe Pose 关键点提取/预处理
│
├── DMMS-GCN/                 # 主模型（武术 / MA-Pose）
│   ├── graph.py             #   邻接矩阵构建（A_phys, A_learn, A_dyn）
│   ├── model.py             #   DMMS-GCN 网络（ST-Block, D-GC, MS-TC）
│   ├── train.py             #   训练入口
│   ├── pipeline.py          #   数据→训练→评估端到端管线
│   ├── utils.py             #   辅助函数（指标、随机种子、日志）
│   └── outputs/             #   日志、图像、检查点、处理后数据
│
├── DMMS-GCN-ablation/       # 消融实验（ST-Block 数量 L = 6/8/10/12）
│   ├── ablation.py
│   ├── ablation2.py
│   ├── data.py / graph.py / model.py / train.py / pipeline.py / utils.py
│   └── outputs/ablation2/
│
├── DMMS-GCN-NTU/            # DMMS-GCN 适配 NTU RGB+D 60
│   └── outputs/processed/   #   *.skeleton.npy + label_map.json
├── DMMS-GCN-NTU120/        # DMMS-GCN 适配 NTU RGB+D 120（支持子集，如 S018–S032）
│   └── outputs/processed/
│
├── 2s-AGCN/                # 基线：双流自适应图卷积网络
├── CTR-GCN/                # 基线：通道级拓扑细化图卷积网络
└── st-gcn/                 # 基线：ST-GCN（含双流版本）
```

---

## 依赖与运行环境

### 硬件（已测试）

| 用途 | 配置 |
| --- | --- |
| **训练** | 1× NVIDIA RTX 4060 Ti（16 GB 显存）；MA-Pose 上 80 个 epoch 约 40 分钟 |
| **边缘推理** | 树莓派 4B（8 GB 内存）+ 普通 USB 摄像头；经 TorchScript 在 CPU 上运行 |

### 软件（已测试）

| 软件包 | 版本 |
| --- | --- |
| Python | 3.9 – 3.11 |
| PyTorch | ≥ 2.0（CUDA 11.8） |
| torchvision | 与 PyTorch 版本匹配 |
| numpy | ≥ 1.23 |
| scipy | ≥ 1.10 |
| scikit-learn | ≥ 1.2（混淆矩阵 / 指标） |
| mediapipe | ≥ 0.10（Pose Landmarker） |
| opencv-python | ≥ 4.7 |
| matplotlib | ≥ 3.6（绘图） |
| tqdm | ≥ 4.64 |
| pyyaml | ≥ 6.0（配置文件） |

> 论文中使用的精确版本已固定在 [`requirements.txt`](./requirements.txt) 中。树莓派上请安装 ARM 版 PyTorch 与 `mediapipe`；推理阶段无需 CUDA。

---

## 安装

```bash
# 1. 克隆仓库
git clone https://github.com/309jessi/DDMS-GCN.git
cd DDMS-GCN

# 2. 创建虚拟环境（conda 或 venv）
conda create -n dmms python=3.10 -y
conda activate dmms

# 3. 安装 PyTorch（选择与 CUDA 版本匹配的构建）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 4. 安装其余依赖
pip install -r requirements.txt
```

---

## 数据集

### MA-Pose（本文构建）

MA-Pose 数据集（Skel-Struct 与 Vid-Skel 两种模态）已在 Figshare 公开：

- **Figshare：** https://figshare.com/articles/dataset/MA-Pose/30455879

包含 **13 类、共 433 段** 视频（Boxing、Changquan、Karate、MixedMartialArts、MuayThai、Sanda、ShaolinKungFu、Taekwondo、TaiChi、Tanglangquan、WingChun、Xingyiquan、ZuiQuan）。

**Skel-Struct 格式。** 每个样本为形状 `(F, 33, 4)` 的 3D NumPy 数组：`F` 为帧数，`33` 为 MediaPipe 关键点数，`4 = (x, y, z, visibility)`。同时提供 JSON 副本以增强可移植性。`x, y` 归一化到 `[0, 1]`；`z` 为相对髋部中心的深度。

> 出于隐私/版权考虑，原始 RGB 视频 **不** 公开分发（采集自公开平台，遵循合理使用原则），仅发布匿名化骨架数据。

下载后请按以下默认路径放置处理后的数据：

```
DMMS-GCN-ablation/outputs/processed/     # MA-Pose（武术）
DMMS-GCN-NTU/outputs/processed/          # NTU RGB+D 60
DMMS-GCN-NTU120/outputs/processed/       # NTU RGB+D 120
```

### NTU RGB+D 60 / 120

从官方 ROSE Lab 网站获取（需注册）：

- https://rose1.ntu.edu.sg/dataset/actionRecognition/

将其转换为带 `label_map.json` 的 `*.skeleton.npy`，放入相应的 `outputs/processed/` 目录。

---

## 数据预处理流程

```bash
# 1. 从原始视频提取 33 个 MediaPipe Pose 关键点
python pose.py --input ./raw_videos --output ./outputs/keypoints

# 2. 将关键点整理为带类别标签的 *_keypoints.npy，并按 8:1:1 划分
python dataset.py --keypoints ./outputs/keypoints --output ./outputs/processed
```

划分采用 **视频级分层策略**：各子集中类别分布均衡，且同一源视频的片段不会出现在不同子集中（避免数据泄露）。最终划分为 346 训练 / 44 验证 / 43 测试样本。所有序列重采样为 `T = 150` 帧。

---

## 模型训练

### 主模型（MA-Pose）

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

### 默认超参数（来自论文）

| 设置 | 取值 |
| --- | --- |
| 优化器 | Adam |
| 基础学习率 | 1 × 10⁻³ |
| 权重衰减 | 3 × 10⁻⁴ |
| 学习率调度 | Cosine Annealing（T_max = 80） |
| 训练轮数 | 80 |
| 批大小 | 32 |
| 损失函数 | 加权交叉熵 + 标签平滑（ε = 0.05） |
| 采样器 | Weighted Random Sampler（处理类别不平衡） |
| 序列长度 | T = 150 帧 |
| 数据增强 | 绕 z 轴旋转（±15°）、缩放 [0.9, 1.1]、高斯噪声、随机丢帧 |
| Dropout | 0.25 |

推理阶段关闭所有数据增强以保证确定性评估。

---

## 模型评估

报告 **Top-1** 与 **Top-5** 准确率，并提供按行归一化的 **混淆矩阵** 以做细粒度误差分析。

```bash
python DMMS-GCN/train.py --eval-only --checkpoint ./DMMS-GCN/outputs/best.pth \
  --data-root ./DMMS-GCN/outputs/processed
```

### MA-Pose 结果

| 模型 | 参数量 (M) | FLOPs (G) | Top-1 (%) | Top-5 (%) |
| --- | --- | --- | --- | --- |
| ST-GCN | 6.22 | 21.57 | 56.32 | 91.95 |
| 2s-AGCN | 3.48 | 12.32 | 82.76 | 98.85 |
| CTR-GCN | 1.46 | 5.32 | 85.06 | 97.70 |
| **DMMS-GCN** | **2.12** | **5.87** | **94.94** | **99.15** |

### NTU RGB+D 结果

| 模型 | 参数量 (M) | NTU60 X-Sub | NTU60 X-View | NTU120 X-Sub | NTU120 X-View |
| --- | --- | --- | --- | --- | --- |
| **DMMS-GCN** | 1.97 | 93.1 | 96.7 | **91.6** | **94.5** |

---

## 消融实验

```bash
# 模块消融（Tri-Stream / D-GC / MS-TC）与深度消融（L = 6/8/10/12）
python DMMS-GCN-ablation/ablation2.py
```

结果写入 `DMMS-GCN-ablation/outputs/ablation2/`。最优深度为 **10 个 ST-Block**（准确率随深度呈钟形趋势；12 个 block 会过平滑/过拟合）。

---

## 实时边缘部署（树莓派 4B）

```bash
# 将训练好的模型优化为 CPU 推理版本
python DMMS-GCN/pipeline.py --export-torchscript --checkpoint ./DMMS-GCN/outputs/best.pth

# 运行实时识别演示（USB 摄像头 + MediaPipe Pose）
python DMMS-GCN/pipeline.py --live --window 150 --stride 30
```

- 滑动窗口：**150 帧**，步长 **30 帧**（约每秒 1 次预测）。
- MediaPipe Pose 约 **10 FPS**；DMMS-GCN 对 150 帧序列的推理约 **120 ms**。
- 端到端延迟约 **1.1–1.3 秒**；CPU 占用约 75%。仅处理抽象骨架数据（保护隐私）。

---

## 复现论文结果

1. 安装依赖（`requirements.txt`），并固定随机种子（已在 `utils.py` 中处理）。
2. 下载 MA-Pose（Figshare）和/或 NTU RGB+D（ROSE Lab），放入上文所示的 `outputs/processed/` 目录。
3. 运行上述训练命令（各 80 个 epoch）。
4. 使用 `--eval-only` 评估；混淆矩阵与收敛曲线将保存到相应的 `outputs/` 目录。

如遇结果偏差，请在 GitHub 提交 issue，并附上环境信息（`pip freeze`）、GPU/驱动版本及所用命令。

---

## 引用

如果您在研究中使用了本代码或 **MA-Pose** 数据集，请引用发表于 **_The Visual Computer_（Springer）** 的以下论文：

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

纯文本：

> Wang, L., Zhang, R., Xu, H., Guo, S. (2026). *Dynamic Multi-Stream Graph Convolutional Networks for Real-Time Martial Arts Action Recognition.* The Visual Computer. Springer.

同时请引用数据集：

> MA-Pose Dataset. Figshare. https://figshare.com/articles/dataset/MA-Pose/30455879

---

## 开源许可

本项目基于 **MIT 许可证** 发布，详见 [`LICENSE`](./LICENSE)。MA-Pose 数据集按其 Figshare 页面所述条款分发。NTU RGB+D 数据集受 ROSE Lab 许可约束，**不** 在本仓库中再分发。

---

## 致谢

本工作基于 **ST-GCN、2s-AGCN、CTR-GCN** 的开源实现，并使用 **Google MediaPipe Pose** 进行关键点提取。感谢 NTU ROSE Lab 提供 NTU RGB+D 数据集。本研究受河北省高等教育教学改革研究与实践项目资助（项目编号 2022GJJG554）。

---

## 联系方式

- **通讯作者：** Shilin Guo —— rscaicai@163.com
- **代码 / 数据集问题：** 请使用 [GitHub Issues](https://github.com/309jessi/DDMS-GCN/issues) 页面。
