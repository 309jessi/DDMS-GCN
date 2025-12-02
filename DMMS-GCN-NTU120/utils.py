# utils.py
# 通用工具：数据扫描、标签映射、分割、种子、设备、日志与检查点

import os
import glob
import json
import random
from pathlib import Path
from typing import List, Tuple, Dict

import torch


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_npy_files(root: str, patterns: List[str] = None) -> List[str]:
    """
    递归扫描数据根目录，返回所有匹配的npy文件路径列表。
    默认匹配: **/*_keypoints.npy 与 **/*.npy
    """
    if patterns is None:
        patterns = ["**/*_keypoints.npy", "**/*.npy"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(str(Path(root) / pat), recursive=True))
    # 去重并排序
    files = sorted(list({str(Path(f)) for f in files}))
    return files


def _parent_label(path: str) -> str:
    """从路径父目录名提取标签字符串。"""
    return Path(path).parent.name


def build_label_map(paths: List[str]) -> Dict[str, int]:
    """
    根据父目录名建立标签到整数的映射，按字典序稳定排序。
    """
    labels = sorted(list({ _parent_label(p) for p in paths }))
    label_map = {lbl: idx for idx, lbl in enumerate(labels)}
    return label_map


def labels_from_paths(paths: List[str], label_map: Dict[str, int]) -> List[int]:
    return [label_map[_parent_label(p)] for p in paths]


def save_label_map(label_map: Dict[str, int], save_path: str) -> None:
    ensure_dir(Path(save_path).parent)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)


def split_train_val(paths: List[str], labels: List[int], val_ratio: float = 0.2, seed: int = 42
                    ) -> Tuple[List[str], List[str], List[int], List[int]]:
    """
    简单随机分割为训练/验证。若后续需要，可换为分层抽样。
    """
    rng = random.Random(seed)
    indices = list(range(len(paths)))
    rng.shuffle(indices)
    split = int(len(indices) * (1 - val_ratio))
    train_idx, val_idx = indices[:split], indices[split:]
    train_paths = [paths[i] for i in train_idx]
    val_paths = [paths[i] for i in val_idx]
    train_labels = [labels[i] for i in train_idx]
    val_labels = [labels[i] for i in val_idx]
    return train_paths, val_paths, train_labels, val_labels


class AverageMeter:
    """用于跟踪平均值和当前值"""
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def save_checkpoint(state: Dict, path: str) -> None:
    ensure_dir(Path(path).parent)
    torch.save(state, path)


def load_checkpoint(path: str, map_location=None) -> Dict:
    return torch.load(path, map_location=map_location)


# ---------------- NTU RGB+D 专用辅助 -----------------
import re

def ntu_action_from_filename(path: str) -> str:
    """从文件名中提取 NTU 的动作标识，比如 'A013'。
    匹配模式: r"A(\d{3})"，不存在则返回空字符串。
    """
    base = Path(path).name
    m = re.search(r"A(\d{3})", base)
    return f"A{m.group(1)}" if m else ""


def build_label_map_ntu(paths: List[str]) -> Dict[str, int]:
    """基于文件名中的 Axxx 构建标签映射，按数字升序排序。"""
    labels = []
    for p in paths:
        a = ntu_action_from_filename(p)
        if a:
            labels.append(a)
    labels = sorted(list(set(labels)), key=lambda s: int(s[1:]))
    return {lbl: idx for idx, lbl in enumerate(labels)}


def labels_from_paths_ntu(paths: List[str], label_map: Dict[str, int]) -> List[int]:
    labels = []
    for p in paths:
        a = ntu_action_from_filename(p)
        if a in label_map:
            labels.append(label_map[a])
        else:
            labels.append(-1)  # 未匹配到标签的样本标记为 -1
    return labels