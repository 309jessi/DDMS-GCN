# wushunet/data.py
# 负责加载你的 .npy 文件并生成 (J, B, M) 三个流

import torch
import numpy as np
from torch.utils.data import Dataset
from graph import WushuGraph
import random
from typing import Optional, Tuple

class WushuFeeder(Dataset):
    """
    加载 process_video.py 生成的 _keypoints.npy 文件
    文件格式: (num_frames, num_keypoints, 4)  [x, y, z, visibility]
    """
    def __init__(self, 
                 data_path_list,      # 包含所有 .npy 文件路径的列表
                 label_list,          # 包含所有对应标签的列表
                 graph: WushuGraph,
                 num_frames=150,      # 目标时序长度
                 is_train=True,
                 visibility_threshold: Optional[float] = None):
        
        self.data_paths = data_path_list
        self.labels = label_list
        self.num_frames = num_frames
        self.is_train = is_train
        self.visibility_threshold = visibility_threshold
        
        # (v1, v2) 用于计算骨骼
        self.bone_pairs = [(v1, v2) for v1, v2 in graph.neighbor_link if v1 < v2]
        self.num_node = graph.num_node

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index) -> Tuple[torch.Tensor, torch.Tensor]:
        # 加载数据
        data_path = self.data_paths[index]
        label = self.labels[index]
        
        try:
            # data_numpy shape: (T, V, C=4) 或 (T, V, C>=3)
            data_numpy = np.load(data_path)
        except Exception as e:
            print(f"错误: 无法加载 {data_path}. {e}")
            # 返回一个空数据，稍后在 collate_fn 中处理
            return None, None

        # 形状规范化
        if data_numpy.ndim != 3:
            print(f"警告: {data_path} 维度为 {data_numpy.shape}, 期望为 (T,V,C)。跳过。")
            return None, None
        T, V, C = data_numpy.shape
        if V != self.num_node:
            print(f"警告: {data_path} 节点数 {V} 与图 {self.num_node} 不符。跳过。")
            return None, None

        # 可见度过滤（可选）
        if C >= 4 and self.visibility_threshold is not None:
            vis = data_numpy[:, :, 3]
            mask = (vis >= self.visibility_threshold).astype(np.float32)
            data_numpy[:, :, 0:3] = data_numpy[:, :, 0:3] * mask[..., None]

        # 1. 时序采样
        data_numpy = self.temporal_sample(data_numpy, self.num_frames, self.is_train)
        
        # 2. 生成三个流 (J, B, M)
        
        # J-Stream (Joints): (T, V, 3)
        # 我们只取 x, y, z。我们假设 visibility 已经被用于预处理。
        if data_numpy.shape[2] < 3:
            print(f"错误: {data_path} 的通道数 {data_numpy.shape[2]} < 3，无法生成三流。")
            return None, None
        joint_data = data_numpy[:, :, 0:3]

        joint_data = self._normalize_sequence(joint_data)
        if self.is_train:
            joint_data = self._augment_sequence(joint_data)
        
        # B-Stream (Bones): (T, V, 3)
        bone_data = np.zeros_like(joint_data)
        for v1, v2 in self.bone_pairs:
            # B-Stream 中，我们将骨骼向量存在 v1 节点上
            bone_data[:, v1, :] = joint_data[:, v1, :] - joint_data[:, v2, :]
        
        # M-Stream (Motion): (T, V, 3)
        motion_data = np.zeros_like(joint_data)
        # 帧间差分
        motion_data[1:, :, :] = joint_data[1:, :, :] - joint_data[:-1, :, :]
        
        # 3. 组合
        # (T, V, 9) -> (C=9, T, V)
        data = np.concatenate([joint_data, bone_data, motion_data], axis=2)
        data = data.transpose((2, 0, 1)) # (C, T, V)
        
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    @staticmethod
    def temporal_sample(data_numpy, target_frames, is_train):
        """
        将 T 帧采样到 target_frames 帧
        """
        T, V, C = data_numpy.shape
        if T == target_frames:
            return data_numpy
        
        if T > target_frames:
            # T 较长，进行采样
            if is_train:
                # 随机采样起始点
                start_idx = random.randint(0, T - target_frames)
                return data_numpy[start_idx : start_idx + target_frames]
            else:
                # 中心采样
                start_idx = (T - target_frames) // 2
                return data_numpy[start_idx : start_idx + target_frames]
        else:
            # T 较短，进行 padding (重复最后一帧)
            padding = np.zeros((target_frames - T, V, C))
            if T > 0:
                padding = np.tile(data_numpy[-1:, :, :], (target_frames - T, 1, 1))
            
            return np.concatenate([data_numpy, padding], axis=0)

    def _normalize_sequence(self, joints):
        T, V, C = joints.shape
        center = np.mean(joints, axis=1, keepdims=True)
        joints = joints - center
        y_range = np.max(joints[:, :, 1], axis=1, keepdims=True) - np.min(joints[:, :, 1], axis=1, keepdims=True)
        scale = np.maximum(y_range, 1e-6)
        scale = np.repeat(scale, V, axis=1)
        joints = joints / scale[..., None]
        return joints

    def _augment_sequence(self, joints):
        T, V, C = joints.shape
        if random.random() < 0.5:
            angle = (random.random() * 30 - 15) * np.pi / 180.0
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)
            R = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=np.float32)
            joints = np.einsum('tvc,cc->tvc', joints, R)
        if random.random() < 0.5:
            s = 1.0 + (random.random() * 0.2 - 0.1)
            joints = joints * s
        if random.random() < 0.5:
            noise = np.random.normal(0, 0.01, size=joints.shape).astype(np.float32)
            joints = joints + noise
        if random.random() < 0.3 and T > 20:
            drop_len = random.randint(5, min(15, T//3))
            start = random.randint(0, T - drop_len)
            keep = np.delete(joints, np.s_[start:start+drop_len], axis=0)
            pad = np.repeat(keep[-1:, :, :], drop_len, axis=0)
            joints = np.concatenate([keep, pad], axis=0)
            if joints.shape[0] != T:
                joints = joints[:T]
        return joints

def collate_fn_filter_none(batch):
    """
    一个 colla_fn 来过滤掉那些加载失败的 (None, None) 样本
    """
    batch = list(filter(lambda x: x[0] is not None, batch))
    if len(batch) == 0:
        return torch.empty(0), torch.empty(0)
    return torch.utils.data.dataloader.default_collate(batch)
