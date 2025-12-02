import json
from pathlib import Path
import torch
import torch.nn.functional as F
from graph import WushuGraph
from model import WushuNet
from app.features import build_feature_9c

class WushuClassifier:
    def __init__(self, checkpoint_path: str, label_map_path: str, num_frames: int = 150, device: str = None):
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with open(label_map_path, 'r', encoding='utf-8') as f:
            lm = json.load(f)
        self.label_map = lm
        self.idx_to_label = {v: k for k, v in lm.items()}
        self.graph = WushuGraph()
        self.model = WushuNet(in_channels=9, num_classes=len(lm), graph_args={'layout':'mediapipe','strategy':'spatial','graph':self.graph}, edge_importance_weighting=True).to(self.device)
        sd = torch.load(str(checkpoint_path), map_location=self.device)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.num_frames = num_frames

    @torch.no_grad()
    def classify_npy(self, npy_path: str, visibility_threshold: float = None, topk: int = 5):
        import numpy as np
        arr = np.load(npy_path)
        x = build_feature_9c(arr, self.graph, num_frames=self.num_frames, visibility_threshold=visibility_threshold).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1).squeeze(0)
        topk_vals, topk_idxs = torch.topk(probs, k=min(topk, probs.size(0)))
        topk_labels = [self.idx_to_label[int(i)] for i in topk_idxs.detach().cpu().numpy().tolist()]
        return {
            'pred_label': topk_labels[0],
            'pred_prob': float(topk_vals[0].item()),
            'topk': list(zip(topk_labels, [float(v.item()) for v in topk_vals]))
        }

    @torch.no_grad()
    def classify_video(self, video_path: str, visibility_threshold: float = None, topk: int = 5):
        from app.skeleton import extract_keypoints_from_video
        arr = extract_keypoints_from_video(video_path)
        x = build_feature_9c(arr, self.graph, num_frames=self.num_frames, visibility_threshold=visibility_threshold).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1).squeeze(0)
        topk_vals, topk_idxs = torch.topk(probs, k=min(topk, probs.size(0)))
        topk_labels = [self.idx_to_label[int(i)] for i in topk_idxs.detach().cpu().numpy().tolist()]
        return {
            'pred_label': topk_labels[0],
            'pred_prob': float(topk_vals[0].item()),
            'topk': list(zip(topk_labels, [float(v.item()) for v in topk_vals]))
        }