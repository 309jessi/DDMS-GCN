import numpy as np
import torch

def temporal_sample(data_numpy: np.ndarray, target_frames: int) -> np.ndarray:
    T, V, C = data_numpy.shape
    if T == target_frames:
        return data_numpy
    if T > target_frames:
        start_idx = (T - target_frames) // 2
        return data_numpy[start_idx:start_idx+target_frames]
    padding = np.tile(data_numpy[-1:, :, :], (target_frames - T, 1, 1)) if T > 0 else np.zeros((target_frames - T, V, C))
    return np.concatenate([data_numpy, padding], axis=0)

def normalize_sequence(joints: np.ndarray) -> np.ndarray:
    T, V, C = joints.shape
    center = np.mean(joints, axis=1, keepdims=True)
    joints = joints - center
    y_max = np.max(joints[:, :, 1], axis=1, keepdims=True)
    y_min = np.min(joints[:, :, 1], axis=1, keepdims=True)
    y_range = y_max - y_min
    scale = np.maximum(y_range, 1e-6)
    scale = np.repeat(scale, V, axis=1)
    joints = joints / scale[..., None]
    return joints

def build_feature_9c(keypoints_npy: np.ndarray, graph, num_frames: int = 150, visibility_threshold: float = None) -> torch.Tensor:
    T, V, C = keypoints_npy.shape
    if C >= 4 and visibility_threshold is not None:
        vis = keypoints_npy[:, :, 3]
        mask = (vis >= visibility_threshold).astype(np.float32)
        keypoints_npy[:, :, 0:3] = keypoints_npy[:, :, 0:3] * mask[..., None]
    data_numpy = temporal_sample(keypoints_npy, num_frames)
    joint_data = data_numpy[:, :, 0:3]
    joint_data = normalize_sequence(joint_data)
    bone_pairs = [(v1, v2) for v1, v2 in graph.neighbor_link if v1 < v2]
    bone_data = np.zeros_like(joint_data)
    for v1, v2 in bone_pairs:
        bone_data[:, v1, :] = joint_data[:, v1, :] - joint_data[:, v2, :]
    motion_data = np.zeros_like(joint_data)
    motion_data[1:, :, :] = joint_data[1:, :, :] - joint_data[:-1, :, :]
    data = np.concatenate([joint_data, bone_data, motion_data], axis=2)
    data = data.transpose((2, 0, 1))
    return torch.tensor(data, dtype=torch.float32)