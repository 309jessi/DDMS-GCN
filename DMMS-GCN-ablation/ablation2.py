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

from graph import WushuGraph as WushuGraphMP
from data import WushuFeeder as WushuFeederMP, collate_fn_filter_none as collate_wushu
from model import ST_Block


class FlopCounter:
    def __init__(self):
        self.macs = 0
        self.handles = []
    def _count_conv2d(self, m, x, y):
        x = x[0]
        out_channels = m.out_channels
        in_channels = m.in_channels
        kh, kw = m.kernel_size
        groups = m.groups
        b = y.shape[0]
        oh = y.shape[2]
        ow = y.shape[3]
        macs = b * out_channels * (in_channels // groups) * kh * kw * oh * ow
        self.macs += int(macs)
    def _count_conv1d(self, m, x, y):
        x = x[0]
        out_channels = m.out_channels
        in_channels = m.in_channels
        k = m.kernel_size[0]
        groups = m.groups
        b = y.shape[0]
        ol = y.shape[2]
        macs = b * out_channels * (in_channels // groups) * k * ol
        self.macs += int(macs)
    def _count_linear(self, m, x, y):
        x = x[0]
        b = x.shape[0]
        macs = b * m.in_features * m.out_features
        self.macs += int(macs)
    def add_hooks(self, model):
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                self.handles.append(m.register_forward_hook(self._count_conv2d))
            elif isinstance(m, nn.Conv1d):
                self.handles.append(m.register_forward_hook(self._count_conv1d))
            elif isinstance(m, nn.Linear):
                self.handles.append(m.register_forward_hook(self._count_linear))
    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def compute_topk(outputs, labels, ks=(1, 5)):
    maxk = min(max(ks), outputs.size(1))
    _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(labels.view(1, -1).expand_as(pred))
    res = []
    for k in ks:
        k_eff = min(k, maxk)
        res.append(correct[:k_eff].reshape(-1).float().sum(0).item())
    return res


def discover_dataset_wushu(processed_dir):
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


def build_loaders_wushu(train_paths, train_labels, val_paths, val_labels, graph, num_frames=150, batch_size=16):
    train_ds = WushuFeederMP(train_paths, train_labels, graph, num_frames=num_frames, is_train=True)
    val_ds = WushuFeederMP(val_paths, val_labels, graph, num_frames=num_frames, is_train=False)
    counts = {}
    for y in train_labels:
        counts[y] = counts.get(y, 0) + 1
    class_weights = {y: 1.0 / c for y, c in counts.items()}
    sample_weights = [class_weights[y] for y in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, collate_fn=collate_wushu)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_wushu)
    return train_loader, val_loader


def discover_dataset_ntu(processed_dir, subset=None):
    label_map_path = Path(processed_dir) / 'label_map.json'
    classes = []
    cls_to_idx = {}
    if label_map_path.exists():
        try:
            with open(label_map_path, 'r', encoding='utf-8') as f:
                lm = json.load(f)
            classes = [k for k, _ in sorted(lm.items(), key=lambda x: x[1])]
            cls_to_idx = {k: v for k, v in lm.items()}
        except Exception:
            classes = []
            cls_to_idx = {}
    paths = []
    labels = []
    import re
    a_pat = re.compile(r"a(\d{3})", re.IGNORECASE)
    for f in sorted(Path(processed_dir).glob('**/*.npy')):
        name = f.name.lower()
        if subset is not None:
            if not any(s in name for s in subset):
                continue
        paths.append(str(f))
        m = a_pat.search(name)
        if m and classes:
            a_lbl = f'A{m.group(1)}'
            labels.append(cls_to_idx.get(a_lbl, 0))
        else:
            labels.append(0)
    if classes:
        return paths, labels, classes
    classes = sorted(list({Path(p).parent.name for p in paths}))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    labels = [cls_to_idx[Path(p).parent.name] for p in paths]
    return paths, labels, classes


class VariableDepthWushuNet(nn.Module):
    def __init__(self, in_channels, num_classes, graph, L=10, edge_importance_weighting=True):
        super().__init__()
        self.graph = graph
        self.num_node = graph.num_node
        A_phys = self.graph.A
        self.data_bn = nn.BatchNorm1d(in_channels * self.num_node)
        channels, strides = build_channels_strides(L)
        self.backbone = nn.ModuleList()
        last_c = in_channels
        for c, s in zip(channels, strides):
            c = (c // 3 + 1) * 3 if c % 3 != 0 else c
            self.backbone.append(ST_Block(last_c, c, self.num_node, A_phys, stride=s, edge_importance_weighting=edge_importance_weighting))
            last_c = c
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


def build_channels_strides(L):
    if L <= 0:
        raise ValueError('L must be positive')
    s1 = max(2, min(5, L - 7)) if L >= 8 else max(2, L // 3)
    s2 = max(2, min(4, L - s1 - 3))
    s3 = max(2, L - s1 - s2)
    while s1 + s2 + s3 < L:
        s3 += 1
    while s1 + s2 + s3 > L:
        s3 = max(2, s3 - 1)
    ch = [64] * s1 + [128] * s2 + [256] * s3
    st = ([1] * s1) + ([2] + [1] * (s2 - 1)) + ([2] + [1] * (s3 - 1))
    return ch, st


def evaluate(model, loader, device, num_classes):
    model.eval()
    total = 0
    top1 = 0.0
    top5 = 0.0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    with torch.no_grad():
        for x, y in loader:
            if x.numel() == 0:
                continue
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            t1, t5 = compute_topk(logits, y, ks=(1, 5))
            top1 += t1
            top5 += t5
            total += y.numel()
            pred = logits.argmax(dim=1)
            for t, p in zip(y.view(-1), pred.view(-1)):
                cm[t.long(), p.long()] += 1
    acc1 = 100.0 * top1 / max(total, 1)
    acc5 = 100.0 * top5 / max(total, 1)
    return acc1, acc5, cm


def train_one(model, train_loader, val_loader, device, epochs, out_dir):
    model.to(device)
    num_classes = model.fcn.out_channels
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_acc = -1.0
    best_path = os.path.join(out_dir, 'best.pth')
    log_path = os.path.join(out_dir, 'train_log.csv')
    os.makedirs(out_dir, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('epoch,train_loss,train_top1,train_top5,val_top1,val_top5\n')
    txt_path = os.path.join(out_dir, 'train_log.txt')
    txt_f = open(txt_path, 'w', encoding='utf-8')
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        total = 0
        top1_sum = 0.0
        top5_sum = 0.0
        for x, y in train_loader:
            if x.numel() == 0:
                continue
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * y.size(0)
            t1, t5 = compute_topk(logits, y, ks=(1, 5))
            top1_sum += t1
            top5_sum += t5
            total += y.numel()
        train_top1 = 100.0 * top1_sum / max(total, 1)
        train_top5 = 100.0 * top5_sum / max(total, 1)
        train_loss = epoch_loss / max(total, 1)
        val_top1, val_top5, _ = evaluate(model, val_loader, device, num_classes)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f'{epoch},{train_loss:.4f},{train_top1:.2f},{train_top5:.2f},{val_top1:.2f},{val_top5:.2f}\n')
        msg = f'[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} top1={train_top1:.2f}% top5={train_top5:.2f}% val_top1={val_top1:.2f}% val_top5={val_top5:.2f}%'
        print(msg)
        txt_f.write(msg + '\n')
        if val_top1 > best_acc:
            best_acc = val_top1
            torch.save({'state_dict': model.state_dict(), 'val_acc': best_acc}, best_path)
    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state['state_dict'])
    val_top1, val_top5, cm = evaluate(model, val_loader, device, num_classes)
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
        for i in range(cm_np.shape[0]):
            for j in range(cm_np.shape[1]):
                if cm_np[i, j] > 0:
                    ax.text(j, i, f'{cm_pct[i, j]:.1f}%', ha='center', va='center', color='black', fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'confusion_matrix.png'), dpi=180)
        plt.close(fig)
    except Exception:
        pass
    txt_f.write(f'Final val Top-1: {val_top1:.2f}% Top-5: {val_top5:.2f}%\n')
    txt_f.close()
    return val_top1, val_top5


def profile_model(model, in_channels, num_frames, num_node):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    counter = FlopCounter()
    counter.add_hooks(model)
    model.eval()
    model.to(device)
    dummy = torch.randn(1, in_channels, num_frames, num_node).to(device)
    with torch.no_grad():
        try:
            _ = model(dummy)
        except Exception:
            counter.clear()
            return None
    macs = counter.macs
    counter.clear()
    return int(macs * 2)


def run_for_dataset(dataset_name, L_values, epochs=80, batch_size=16, num_frames=150):
    root = Path(__file__).resolve().parent
    out_root = root / 'outputs' / 'ablation2' / dataset_name
    os.makedirs(out_root, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if dataset_name == 'wushu':
        graph = WushuGraphMP()
        processed_dir = root / 'outputs' / 'processed'
        paths, labels, class_names = discover_dataset_wushu(processed_dir)
        train_paths, train_labels, val_paths, val_labels = stratified_split(paths, labels, train_ratio=0.8)
        train_loader, val_loader = build_loaders_wushu(train_paths, train_labels, val_paths, val_labels, graph, num_frames=num_frames, batch_size=batch_size)
        num_classes = len(class_names)
        build_graph = lambda: WushuGraphMP()
    elif dataset_name == 'nturgb+d_skeletons':
        base = root.parent / 'DMMS-GCN-NTU'
        import importlib.util
        spec_g = importlib.util.spec_from_file_location('graph_ntu', str(base / 'graph.py'))
        graph_mod = importlib.util.module_from_spec(spec_g)
        spec_g.loader.exec_module(graph_mod)
        spec_d = importlib.util.spec_from_file_location('data_ntu', str(base / 'data.py'))
        data_mod = importlib.util.module_from_spec(spec_d)
        spec_d.loader.exec_module(data_mod)
        graph = graph_mod.WushuGraph(layout='ntu', strategy='spatial')
        processed_dir = base / 'outputs' / 'processed'
        if not processed_dir.exists():
            raise FileNotFoundError(str(processed_dir))
        paths, labels, classes = discover_dataset_ntu(processed_dir, subset=None)
        train_paths, train_labels, val_paths, val_labels = stratified_split(paths, labels, train_ratio=0.8)
        counts = {}
        for y in train_labels:
            counts[y] = counts.get(y, 0) + 1
        class_weights = {y: 1.0 / c for y, c in counts.items()}
        sample_weights = [class_weights[y] for y in train_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(data_mod.NTUFeeder(train_paths, train_labels, graph, num_frames=num_frames, is_train=True), batch_size=batch_size, sampler=sampler, num_workers=0, collate_fn=data_mod.collate_fn_filter_none)
        val_loader = DataLoader(data_mod.NTUFeeder(val_paths, val_labels, graph, num_frames=num_frames, is_train=False), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=data_mod.collate_fn_filter_none)
        num_classes = len(classes)
        build_graph = lambda: graph_mod.WushuGraph(layout='ntu', strategy='spatial')
    elif dataset_name == 'nturgbd_skeletons_s018_to_s032':
        base = root.parent / 'DMMS-GCN-NTU120'
        import importlib.util
        spec_g = importlib.util.spec_from_file_location('graph_ntu120', str(base / 'graph.py'))
        graph_mod = importlib.util.module_from_spec(spec_g)
        spec_g.loader.exec_module(graph_mod)
        spec_d = importlib.util.spec_from_file_location('data_ntu120', str(base / 'data.py'))
        data_mod = importlib.util.module_from_spec(spec_d)
        spec_d.loader.exec_module(data_mod)
        graph = graph_mod.WushuGraph(layout='ntu', strategy='spatial')
        processed_dir = base / 'outputs' / 'processed'
        if not processed_dir.exists():
            raise FileNotFoundError(str(processed_dir))
        subset_tokens = [f's{str(i).zfill(3)}' for i in range(18, 33)]
        paths, labels, classes = discover_dataset_ntu(processed_dir, subset=subset_tokens)
        train_paths, train_labels, val_paths, val_labels = stratified_split(paths, labels, train_ratio=0.8)
        counts = {}
        for y in train_labels:
            counts[y] = counts.get(y, 0) + 1
        class_weights = {y: 1.0 / c for y, c in counts.items()}
        sample_weights = [class_weights[y] for y in train_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(data_mod.NTUFeeder(train_paths, train_labels, graph, num_frames=num_frames, is_train=True), batch_size=batch_size, sampler=sampler, num_workers=0, collate_fn=data_mod.collate_fn_filter_none)
        val_loader = DataLoader(data_mod.NTUFeeder(val_paths, val_labels, graph, num_frames=num_frames, is_train=False), batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=data_mod.collate_fn_filter_none)
        num_classes = len(classes)
        build_graph = lambda: graph_mod.WushuGraph(layout='ntu', strategy='spatial')
    else:
        raise ValueError('unknown dataset: ' + dataset_name)

    summary = {}
    for L in L_values:
        out_dir = out_root / f'L{L}'
        graph_i = build_graph()
        model = VariableDepthWushuNet(in_channels=9, num_classes=num_classes, graph=graph_i, L=L, edge_importance_weighting=True)
        acc1, acc5 = train_one(model, train_loader, val_loader, device, epochs, str(out_dir))
        params = int(sum(p.numel() for p in model.parameters()))
        flops = profile_model(model, in_channels=9, num_frames=num_frames, num_node=graph_i.num_node)
        metrics = {
            'top1': acc1,
            'top5': acc5,
            'params': params,
            'flops': flops,
            'L': L,
            'dataset': dataset_name
        }
        with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        summary[f'L{L}'] = metrics
    with open(out_root / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump({'dataset': dataset_name, 'configs': summary}, f, ensure_ascii=False, indent=2)


def run_ablation2():
    datasets = ['wushu', 'nturgb+d_skeletons', 'nturgbd_skeletons_s018_to_s032']
    L_values = [6, 8, 10, 12]
    root = Path(__file__).resolve().parent
    out_root_all = root / 'outputs' / 'ablation2'
    os.makedirs(out_root_all, exist_ok=True)
    all_summary = {}
    for ds in datasets:
        run_for_dataset(ds, L_values, epochs=80, batch_size=16, num_frames=150)
        ds_summary_path = out_root_all / ds / 'summary.json'
        try:
            with open(ds_summary_path, 'r', encoding='utf-8') as f:
                all_summary[ds] = json.load(f)
        except Exception:
            all_summary[ds] = None
    with open(out_root_all / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    run_ablation2()