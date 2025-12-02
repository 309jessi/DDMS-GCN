import os
import json
import math
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from graph import WushuGraph
from data import WushuFeeder, collate_fn_filter_none
from model import DynamicGraphConv, MultiScaleTCN


class StaticGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_node, A_phys, edge_importance_weighting: bool = False):
        super().__init__()
        self.num_node = num_node
        self.register_buffer('A_phys', torch.tensor(A_phys, dtype=torch.float32))
        self.gcn_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        N, C, T, V = x.shape
        A_total = self.A_phys
        A_total = torch.relu(A_total)
        A_total = A_total / (A_total.sum(dim=-1, keepdim=True) + 1e-6)
        A_total = A_total.unsqueeze(0).unsqueeze(1).expand(N, 1, V, V)
        x_gcn = self.gcn_conv(x)
        x_gcn = x_gcn.permute(0, 2, 1, 3)
        x_gcn = torch.matmul(x_gcn, A_total)
        x_gcn = x_gcn.permute(0, 2, 1, 3)
        return x_gcn


class SingleScaleTCN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), stride=(stride, 1), padding=(padding, 0)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels or stride != 1 else (lambda x: x)

    def forward(self, x):
        res = self.residual(x)
        out = self.tcn(x)
        out = out + res
        return F.relu(out)


class AblationSTBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_node, A_phys, stride=1, use_dynamic=False, use_multiscale=False):
        super().__init__()
        if use_dynamic:
            self.gcn = DynamicGraphConv(in_channels, out_channels, num_node, A_phys, edge_importance_weighting=True)
        else:
            self.gcn = StaticGraphConv(in_channels, out_channels, num_node, A_phys, edge_importance_weighting=False)

        if use_multiscale:
            c = out_channels
            if c % 3 != 0:
                c = (c // 3 + 1) * 3
            if c != out_channels:
                self.gcn_adapter = nn.Conv2d(out_channels, c, 1)
                out_channels = c
            else:
                self.gcn_adapter = None
            self.tcn = MultiScaleTCN(out_channels, out_channels, kernel_sizes=[3, 5, 7], stride=stride)
        else:
            self.gcn_adapter = None
            self.tcn = SingleScaleTCN(out_channels, out_channels, kernel_size=3, stride=stride)

        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels or stride != 1 else (lambda x: x)

        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(p=0.25)

    def forward(self, x):
        res = self.residual(x)
        x_gcn = self.gcn(x)
        if self.gcn_adapter:
            x_gcn = self.gcn_adapter(x_gcn)
        x_tcn = self.tcn(x_gcn)
        out = self.bn(x_tcn)
        out = out + res
        out = self.dropout(out)
        return F.relu(out)


class AblationNet(nn.Module):
    def __init__(self, in_channels, num_classes, graph, use_dynamic=False, use_multiscale=False):
        super().__init__()
        self.graph = graph
        self.num_node = graph.num_node
        A_phys = graph.A
        self.data_bn = nn.BatchNorm1d(in_channels * self.num_node)
        channels = [64, 64, 64, 64, 128, 128, 128, 256, 256, 256]
        strides = [1, 1, 1, 1, 2, 1, 1, 2, 1, 1]
        self.backbone = nn.ModuleList()
        last_c = in_channels
        for c, s in zip(channels, strides):
            target_c = c
            if use_multiscale and (target_c % 3 != 0):
                target_c = (target_c // 3 + 1) * 3
            self.backbone.append(AblationSTBlock(last_c, target_c, self.num_node, A_phys, stride=s, use_dynamic=use_dynamic, use_multiscale=use_multiscale))
            last_c = target_c
        self.fcn = nn.Conv2d(last_c, num_classes, kernel_size=1)

    def forward(self, x):
        N, C, T, V = x.shape
        x = x.permute(0, 1, 3, 2).reshape(N, C * V, T)
        x = self.data_bn(x)
        x = x.reshape(N, C, V, T).permute(0, 1, 3, 2)
        for layer in self.backbone:
            x = layer(x)
        x_pool = F.adaptive_avg_pool2d(x, (None, 1))
        x_pool = F.adaptive_avg_pool2d(x_pool, (1, 1))
        logits = self.fcn(x_pool).reshape(N, -1)
        return logits


def discover_dataset(processed_dir):
    classes = []
    paths = []
    labels = []
    for entry in sorted(Path(processed_dir).iterdir()):
        if entry.is_dir():
            cls_name = entry.name
            classes.append(cls_name)
            for f in sorted(entry.glob('*_keypoints.npy')):
                paths.append(str(f))
                labels.append(cls_name)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    label_ids = [cls_to_idx[l] for l in labels]
    return paths, label_ids, classes


def stratified_split(paths, labels, train_ratio=0.8, seed=42):
    random.seed(seed)
    by_class = {}
    for p, y in zip(paths, labels):
        by_class.setdefault(y, []).append(p)
    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    for y, arr in by_class.items():
        random.shuffle(arr)
        n = len(arr)
        k = int(math.ceil(n * train_ratio))
        for p in arr[:k]:
            train_paths.append(p)
            train_labels.append(y)
        for p in arr[k:]:
            val_paths.append(p)
            val_labels.append(y)
    return train_paths, train_labels, val_paths, val_labels


def build_loaders(train_paths, train_labels, val_paths, val_labels, graph, num_frames=150, batch_size=16):
    train_ds = WushuFeeder(train_paths, train_labels, graph, num_frames=num_frames, is_train=True)
    val_ds = WushuFeeder(val_paths, val_labels, graph, num_frames=num_frames, is_train=False)
    counts = {}
    for y in train_labels:
        counts[y] = counts.get(y, 0) + 1
    class_weights = {y: 1.0 / c for y, c in counts.items()}
    sample_weights = [class_weights[y] for y in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, collate_fn=collate_fn_filter_none)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn_filter_none)
    return train_loader, val_loader


def evaluate(model, loader, device, num_classes, in_channels):
    model.eval()
    total = 0
    correct = 0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    with torch.no_grad():
        for x, y in loader:
            if x.numel() == 0:
                continue
            if in_channels == 3:
                x = x[:, 0:3, :, :]
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            for t, p in zip(y.view(-1), pred.view(-1)):
                cm[t.long(), p.long()] += 1
    acc = 100.0 * correct / max(total, 1)
    return acc, cm


def train_one(model, train_loader, val_loader, device, epochs, out_dir, in_channels, class_names=None):
    model.to(device)
    num_classes = model.fcn.out_channels
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_acc = -1.0
    best_path = os.path.join(out_dir, 'best.pth')
    log_path = os.path.join(out_dir, 'train_log.csv')
    os.makedirs(out_dir, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('epoch,train_loss,train_acc,val_acc\n')
    txt_path = os.path.join(out_dir, 'train_log.txt')
    txt_f = open(txt_path, 'w', encoding='utf-8')
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        total = 0
        correct = 0
        for x, y in train_loader:
            if x.numel() == 0:
                continue
            if in_channels == 3:
                x = x[:, 0:3, :, :]
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
        train_acc = 100.0 * correct / max(total, 1)
        train_loss = epoch_loss / max(total, 1)
        val_acc, _ = evaluate(model, val_loader, device, num_classes, in_channels)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f'{epoch},{train_loss:.4f},{train_acc:.2f},{val_acc:.2f}\n')
        msg = f'[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.2f}% val_acc={val_acc:.2f}%'
        print(msg)
        txt_f.write(msg + '\n')
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'state_dict': model.state_dict(), 'val_acc': best_acc}, best_path)
    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state['state_dict'])
    val_acc, cm = evaluate(model, val_loader, device, num_classes, in_channels)
    torch.save(cm, os.path.join(out_dir, 'confusion_matrix.pt'))
    try:
        import os as _os
        _os.environ['MPLBACKEND'] = 'Agg'
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        cm_np = cm.cpu().numpy().astype(float)
        row_sum = cm_np.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        cm_pct = cm_np / row_sum * 100.0
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm_np, interpolation='nearest', cmap='Blues')
        fig.colorbar(im, ax=ax)
        ax.set_title('Confusion Matrix')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        if class_names is not None:
            ax.set_xticks(np.arange(len(class_names)))
            ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)
            ax.set_yticks(np.arange(len(class_names)))
            ax.set_yticklabels(class_names, fontsize=8)
        # 标注非零百分比
        for i in range(cm_np.shape[0]):
            for j in range(cm_np.shape[1]):
                if cm_np[i, j] > 0:
                    ax.text(j, i, f'{cm_pct[i, j]:.1f}%', ha='center', va='center', color='black', fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'confusion_matrix.png'), dpi=180)
        plt.close(fig)
    except Exception:
        pass
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'best_val_acc': best_acc, 'final_val_acc': val_acc}, f, ensure_ascii=False, indent=2)
    txt_f.write(f'Best val acc: {best_acc:.2f}%\nFinal val acc: {val_acc:.2f}%\n')
    txt_f.close()


def run_ablation():
    root = Path(__file__).resolve().parent
    processed_dir = root / 'outputs' / 'processed'
    out_root = root / 'outputs' / 'ablation'
    os.makedirs(out_root, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    graph = WushuGraph()
    paths, labels, class_names = discover_dataset(processed_dir)
    train_paths, train_labels, val_paths, val_labels = stratified_split(paths, labels, train_ratio=0.8)
    train_loader, val_loader = build_loaders(train_paths, train_labels, val_paths, val_labels, graph, num_frames=150, batch_size=16)
    num_classes = len(class_names)
    configs = [
        {'name': '1_baseline_J_static_TCN', 'in_channels': 3, 'use_dynamic': False, 'use_multiscale': False},
        {'name': '2_tri_stream_static_TCN', 'in_channels': 9, 'use_dynamic': False, 'use_multiscale': False},
        {'name': '3_J_DGC_TCN', 'in_channels': 3, 'use_dynamic': True,  'use_multiscale': False},
        {'name': '4_J_static_MS-TC', 'in_channels': 3, 'use_dynamic': False, 'use_multiscale': True},
        {'name': '5_J_DGC_MS-TC', 'in_channels': 3, 'use_dynamic': True,  'use_multiscale': True},
    ]
    summary = {}
    for cfg in configs:
        out_dir = out_root / cfg['name']
        model = AblationNet(in_channels=cfg['in_channels'], num_classes=num_classes, graph=graph, use_dynamic=cfg['use_dynamic'], use_multiscale=cfg['use_multiscale'])
        train_one(model, train_loader, val_loader, device, epochs=80, out_dir=str(out_dir), in_channels=cfg['in_channels'], class_names=class_names)
        with open(os.path.join(out_dir, 'metrics.json'), 'r', encoding='utf-8') as f:
            metrics = json.load(f)
        summary[cfg['name']] = metrics
    with open(out_root / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump({'class_names': class_names, 'configs': summary}, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    run_ablation()