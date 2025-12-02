# train.py
# 主训练脚本（端到端可运行，含日志与可视化输出）

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# 自有模块
from graph import WushuGraph
from data import WushuFeeder, NTUFeeder, collate_fn_filter_none
from model import WushuNet
from utils import (
    ensure_dir, seed_all, get_device, list_npy_files,
    build_label_map, labels_from_paths, save_label_map,
    split_train_val,
    build_label_map_ntu, labels_from_paths_ntu
)

# 新增：计算Top-K正确数
def compute_topk_correct(outputs: torch.Tensor, labels: torch.Tensor, ks=(1, 5)):
    maxk = min(max(ks), outputs.size(1))
    _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()  # (maxk, N)
    correct = pred.eq(labels.view(1, -1).expand_as(pred))
    res = []
    for k in ks:
        k_eff = min(k, maxk)
        correct_k = correct[:k_eff].reshape(-1).float().sum(0).item()
        res.append(correct_k)
    return res


def make_output_dirs(base_dir: str):
    base = Path(base_dir)
    processed = base / 'processed'
    checkpoints = base / 'checkpoints'
    logs = base / 'logs'
    figures = base / 'figures'
    for d in [processed, checkpoints, logs, figures]:
        ensure_dir(str(d))
    return {
        'base': base,
        'processed': processed,
        'checkpoints': checkpoints,
        'logs': logs,
        'figures': figures
    }


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    total = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for data, labels in pbar:
        if data.shape[0] == 0:
            continue  # 跳过空 batch
        
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        
        outputs = model(data)  # logits: (N, num_classes)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total += labels.size(0)
        t1, t5 = compute_topk_correct(outputs, labels, ks=(1, 5))
        top1_sum += t1
        top5_sum += t5
        
        pbar.set_postfix(loss=total_loss/max(total,1), 
                         top1=100.*top1_sum/max(total,1), 
                         top5=100.*top5_sum/max(total,1))
        
    avg_loss = total_loss / max(len(loader), 1)
    train_top1 = 100. * top1_sum / max(total, 1)
    train_top5 = 100. * top5_sum / max(total, 1)
    return avg_loss, train_top1, train_top5


@torch.no_grad()
def evaluate(model, loader, criterion, device, epoch, collect_preds=False):
    model.eval()
    total_loss = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    total = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]")
    for data, labels in pbar:
        if data.shape[0] == 0:
            continue
            
        data, labels = data.to(device), labels.to(device)
        outputs = model(data)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item()
        total += labels.size(0)
        t1, t5 = compute_topk_correct(outputs, labels, ks=(1, 5))
        top1_sum += t1
        top5_sum += t5
        
        if collect_preds:
            predicted = torch.argmax(outputs, dim=1)
            all_preds.append(predicted.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())
        
        pbar.set_postfix(loss=total_loss/max(total,1), 
                         top1=100.*top1_sum/max(total,1), 
                         top5=100.*top5_sum/max(total,1))
        
    avg_loss = total_loss / max(len(loader), 1)
    val_top1 = 100. * top1_sum / max(total, 1)
    val_top5 = 100. * top5_sum / max(total, 1)
    if collect_preds:
        return avg_loss, val_top1, val_top5, np.concatenate(all_preds, axis=0), np.concatenate(all_labels, axis=0)
    return avg_loss, val_top1, val_top5


def plot_training_curves(history, figures_dir: Path):
    # history: list of dicts {epoch, train_loss, train_top1, train_top5, val_loss, val_top1, val_top5}
    epochs = [h['epoch'] for h in history]
    train_loss = [h['train_loss'] for h in history]
    val_loss = [h['val_loss'] for h in history]
    train_top1 = [h['train_top1'] for h in history]
    val_top1 = [h['val_top1'] for h in history]
    train_top5 = [h['train_top5'] for h in history]
    val_top5 = [h['val_top5'] for h in history]

    plt.figure(figsize=(13,5))
    plt.subplot(1,2,1)
    plt.plot(epochs, train_loss, label='Train Loss')
    plt.plot(epochs, val_loss, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='best', frameon=False)
    plt.grid(True)

    plt.subplot(1,2,2)
    plt.plot(epochs, train_top1, label='Train Top-1')
    plt.plot(epochs, val_top1, label='Val Top-1')
    plt.plot(epochs, train_top5, label='Train Top-5')
    plt.plot(epochs, val_top5, label='Val Top-5')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend(loc='best', frameon=False)
    plt.grid(True)

    out_path = figures_dir / 'training_history.png'
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight', dpi=200)
    plt.close()


def plot_confusion_matrix(preds, labels, label_map, figures_dir: Path, normalize=True):
    # preds, labels: 1D numpy arrays
    num_classes = len(label_map)
    cm_counts = np.zeros((num_classes, num_classes), dtype=np.int32)
    for gt, pr in zip(labels, preds):
        cm_counts[gt, pr] += 1

    # 归一化用于颜色与百分比显示（保留原计数用于是否标注判断）
    if normalize:
        cm = cm_counts.astype(np.float32)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, np.maximum(row_sums, 1e-6))
    else:
        cm = cm_counts.astype(np.float32)

    # 可读标签顺序与 label_map 枚举顺序一致
    idx_to_label = {v: k for k, v in label_map.items()}
    tick_labels = [idx_to_label[i] for i in range(num_classes)]

    # 根据类别数量动态调整画布，避免坐标遮挡
    fig_w = max(12, num_classes * 0.5)
    fig_h = max(10, num_classes * 0.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title('Confusion Matrix (row-normalized %)' if normalize else 'Confusion Matrix (counts)')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(tick_labels)
    ax.set_yticklabels(tick_labels)
    # 避免 45° 倾斜，使用 90° 垂直标签以减少遮挡，并上移到顶部
    ax.tick_params(axis='x', labelsize=8, pad=2, rotation=90)
    ax.tick_params(axis='y', labelsize=8)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')

    # 仅标注：对角线（正确）与有误分类的单元格；其它置空
    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            annotate = (i == j) or (cm_counts[i, j] > 0 and i != j)
            if not annotate:
                continue
            if normalize:
                # 对角线上用粗体，统一 1 位小数百分比
                text = f"{cm[i, j] * 100:.1f}%"
            else:
                text = str(int(cm_counts[i, j]))
            ax.text(
                j, i, text,
                ha='center', va='center', clip_on=False,
                color='white' if cm[i, j] > thresh else 'black',
                fontsize=9, fontweight='bold' if i == j else 'normal'
            )

    fig.tight_layout(pad=1.2)
    out_path = figures_dir / 'confusion_matrix.png'
    fig.savefig(out_path, bbox_inches='tight', dpi=200)
    plt.close(fig)


def main(args):
    seed_all(args.seed)
    device = get_device()
    print(f"使用设备: {device}")

    # 0. 输出目录结构
    out_dirs = make_output_dirs(args.outputs_dir)

    # 1. 扫描数据（从指定 data_root）
    print("正在扫描数据...")
    all_npy_files = list_npy_files(args.data_root)
    if args.dataset_type.lower() in ('ntu', 'ntu-rgb+d'):
        # 仅保留 NTU 的 .skeleton.npy 文件
        all_npy_files = [p for p in all_npy_files if p.endswith('.skeleton.npy') or '.skeleton.' in p]
    if not all_npy_files:
        print(f"错误: 在 {args.data_root} 中未找到 .npy 文件。")
        print("请先运行预处理，将NTU skeleton txt转为npy；或检查路径。")
        return

    # 建立标签映射并保存到 outputs/processed
    if args.dataset_type.lower() in ('ntu', 'ntu-rgb+d'):
        label_map = build_label_map_ntu(all_npy_files)
        all_labels = labels_from_paths_ntu(all_npy_files, label_map)
        # 过滤掉未匹配标签的样本
        filt = [(p, y) for p, y in zip(all_npy_files, all_labels) if y != -1]
        all_npy_files = [p for p, _ in filt]
        all_labels = [y for _, y in filt]
    else:
        label_map = build_label_map(all_npy_files)
        all_labels = labels_from_paths(all_npy_files, label_map)

    num_classes = len(label_map)
    save_label_map(label_map, str(out_dirs['processed'] / 'label_map.json'))
    print(f"类别数量: {num_classes}; 标签映射已保存到 {out_dirs['processed'] / 'label_map.json'}")

    # 2. 划分训练/验证
    train_files, val_files, train_labels, val_labels = split_train_val(
        all_npy_files, all_labels, val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"样本总数: {len(all_npy_files)}; 训练: {len(train_files)}; 验证: {len(val_files)}")

    # 3. 初始化图
    if args.dataset_type.lower() in ('ntu', 'ntu-rgb+d'):
        graph = WushuGraph(layout='ntu', strategy='spatial')
    else:
        graph = WushuGraph(layout='mediapipe', strategy='spatial')
    graph_args = {'layout': args.dataset_type.lower(), 'strategy': 'spatial', 'graph': graph}

    # 4. Dataloaders
    if args.dataset_type.lower() in ('ntu', 'ntu-rgb+d'):
        train_dataset = NTUFeeder(train_files, train_labels, graph, num_frames=args.num_frames, is_train=True)
        val_dataset = NTUFeeder(val_files, val_labels, graph, num_frames=args.num_frames, is_train=False)
    else:
        train_dataset = WushuFeeder(train_files, train_labels, graph, num_frames=args.num_frames, is_train=True,
                                    visibility_threshold=args.visibility_threshold)
        val_dataset = WushuFeeder(val_files, val_labels, graph, num_frames=args.num_frames, is_train=False,
                                  visibility_threshold=args.visibility_threshold)
    
    train_loader = DataLoader(train_dataset, 
                              batch_size=args.batch_size, 
                              shuffle=True, 
                              num_workers=args.num_workers,
                              collate_fn=collate_fn_filter_none,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, 
                            batch_size=args.batch_size, 
                            shuffle=False, 
                            num_workers=args.num_workers,
                            collate_fn=collate_fn_filter_none,
                            pin_memory=True)

    # 5. 模型, 优化器, 损失函数
    model = WushuNet(in_channels=9, # J(3) + B(3) + M(3)
                     num_classes=num_classes,
                     graph_args=graph_args,
                     edge_importance_weighting=True,
                     dropout_p=args.dropout).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # 6. 训练循环 + 记录历史
    best_acc = 0.0
    best_path = out_dirs['checkpoints'] / "wushunet_best.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_top1, train_top5 = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_loss, val_top1, val_top5 = evaluate(model, val_loader, criterion, device, epoch)  # 不收集预测，节省显存
        
        scheduler.step()
        
        print(f"Epoch {epoch} 结果: "
              f"Train Loss: {train_loss:.4f}, Train Top-1: {train_top1:.2f}%, Train Top-5: {train_top5:.2f}%, "
              f"Val Loss: {val_loss:.4f}, Val Top-1: {val_top1:.2f}%, Val Top-5: {val_top5:.2f}%")
        
        history.append({'epoch': epoch, 'train_loss': train_loss, 'train_top1': train_top1, 'train_top5': train_top5,
                        'val_loss': val_loss, 'val_top1': val_top1, 'val_top5': val_top5})

        if val_top1 > best_acc:
            best_acc = val_top1
            torch.save(model.state_dict(), str(best_path))
            print(f"模型已保存至: {best_path} (Best Top-1: {best_acc:.2f}%)")

    # 7. 保存训练日志 CSV
    log_csv = out_dirs['logs'] / 'train_log.csv'
    with open(log_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch','train_loss','train_top1','train_top5','val_loss','val_top1','val_top5'])
        writer.writeheader()
        for h in history:
            writer.writerow(h)
    print(f"训练日志已保存: {log_csv}")

    # 8. 绘制训练曲线
    plot_training_curves(history, out_dirs['figures'])
    print(f"训练曲线已保存: {out_dirs['figures'] / 'training_history.png'}")

    # 9. 载入最佳模型，收集验证集预测并绘制混淆矩阵
    if best_path.exists():
        model.load_state_dict(torch.load(str(best_path), map_location=device))
        val_loss, val_top1, val_top5, preds, labels = evaluate(model, val_loader, criterion, device, epoch='Best', collect_preds=True)
        print(f"Best模型评估: Val Loss: {val_loss:.4f}, Val Top-1: {val_top1:.2f}%, Val Top-5: {val_top5:.2f}%")
        plot_confusion_matrix(preds, labels, label_map, out_dirs['figures'], normalize=True)
        print(f"混淆矩阵已保存: {out_dirs['figures'] / 'confusion_matrix.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='WushuNet 训练脚本')
    # 路径参数
    parser.add_argument('--data-root', type=str, required=True, help='数据集 .npy 文件的根目录')
    parser.add_argument('--outputs-dir', type=str, default='./outputs', help='所有输出保存的根目录')
    
    # 训练参数
    parser.add_argument('--batch-size', type=int, default=32, help='批量大小')
    parser.add_argument('--epochs', type=int, default=80, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--weight-decay', type=float, default=3e-4, help='权重衰减')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='验证集比例')
    
    # 数据参数
    parser.add_argument('--num-frames', type=int, default=150, help='采样帧数')
    parser.add_argument('--num-workers', type=int, default=0, help='数据加载器工作进程数(Windows建议0)')
    parser.add_argument('--visibility-threshold', type=float, default=None, help='可见度阈值过滤(可选，mediapipe数据适用)')
    parser.add_argument('--dataset-type', type=str, default='mediapipe', help='数据类型: mediapipe 或 ntu')
    parser.add_argument('--label-smoothing', type=float, default=0.05, help='交叉熵标签平滑系数')
    parser.add_argument('--dropout', type=float, default=0.4, help='分类头 dropout 概率')

    args = parser.parse_args()
    ensure_dir(args.outputs_dir)
    
    main(args)