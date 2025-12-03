# Wushu Skeleton Action Recognition (简要说明)

本仓库包含基于人体骨架的武术/动作识别研究代码与参考实现，核心模型为 DMMS-GCN（多流、多尺度图卷积），并附带多个主流基线与消融实验。

## 目录简介

- 2s-AGCN
  - 两流自适应图卷积网络的参考实现与配置，含 `data/`、`graph/`、`model/`、训练脚本与日志。
- CTR-GCN
  - CTR-GCN 基线代码与配置，含 `data/`、`graph/`、`model/`、训练脚本与日志。
- DMMS-GCN
  - 主模型（WushuNet）在武术数据集上的实现与训练管线：`graph.py`、`model.py`、`train.py`、`pipeline.py`、`utils.py`，以及 `outputs/`（日志、图像、检查点、处理后数据）。
- DMMS-GCN-ablation
  - 消融实验与简化模型：`ablation.py`、`ablation2.py`（按 ST-Blocks 数量 L=6/8/10/12 的消融），配套 `data.py`、`graph.py`、`model.py`、`train.py`、`pipeline.py`、`utils.py`，输出在 `outputs/ablation2/`。
- DMMS-GCN-NTU
  - DMMS-GCN 在 NTU RGB+D（60 类）上的适配与训练脚本，`outputs/processed/` 放置 NTU 的处理后 `.skeleton.npy` 与 `label_map.json`。
- DMMS-GCN-NTU120
  - DMMS-GCN 在 NTU RGB+D 120 类上的适配与训练脚本，`outputs/processed/` 放置处理后数据；支持指定子集（如 S018–S032）。
- st-gcn
  - ST-GCN 参考实现与配置（含 two-stream 版本），用于对比与参考。
- dataset.py
  - 关键点数据集生成/整理脚本（将原始视频转为 `*_keypoints.npy` 并按类别组织）。
- pose.py
  - 骨架关键点提取/处理相关脚本（配合 MediaPipe/OpenPose 等的预处理使用）。
- requirements.txt
  - Python 依赖列表。

## 快速开始

- 训练主模型（武术数据集）：
  - `python DMMS-GCN/train.py --data-root ./DMMS-GCN/outputs/processed --outputs-dir ./DMMS-GCN/outputs`
- 运行消融实验（L=6/8/10/12；Wushu/NTU60/NTU120子集）：
  - `python DMMS-GCN-ablation/ablation2.py`

提示：NTU60 与 NTU120 的处理后数据路径固定为 `DMMS-GCN-NTU/outputs/processed` 与 `DMMS-GCN-NTU120/outputs/processed`；武术数据处理后数据默认在 `DMMS-GCN-ablation/outputs/processed`。

