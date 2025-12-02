# pipeline.py
# 端到端管线：如需则触发dataset.py生成关键点 -> 拷贝到DMMS-GCN/outputs/processed -> 调用训练并生成可视化

import argparse
import os
import sys
import subprocess
from pathlib import Path
import shutil

from utils import ensure_dir, list_npy_files
from train import main as train_main


def find_repo_root() -> Path:
    # 本文件在 DMMS-GCN/ 下，根目录是其上一级
    return Path(__file__).resolve().parent.parent


def maybe_run_dataset_py(repo_root: Path) -> None:
    """
    若根目录下 dataset 中没有 *_keypoints.npy，则尝试运行 dataset.py 生成。
    """
    dataset_dir = repo_root / 'dataset'
    npy_files = list_npy_files(str(dataset_dir))
    if npy_files:
        print(f"检测到已有关键点文件 {len(npy_files)} 个，跳过 dataset.py")
        return
    
    dataset_py = repo_root / 'dataset.py'
    wushu_dir = repo_root / 'wushu'
    if not dataset_py.exists():
        print("警告：未找到 dataset.py，无法自动生成关键点。请手动确认。")
        return
    if not wushu_dir.exists():
        print("警告：未找到 wushu 原始视频目录，无法运行 dataset.py。")
        return

    print("未检测到关键点 .npy，正在调用 dataset.py 生成...")
    # 使用系统 Python 运行 dataset.py
    cmd = [sys.executable, str(dataset_py)]
    try:
        subprocess.run(cmd, check=True)
        print("dataset.py 运行完成。")
    except subprocess.CalledProcessError as e:
        print(f"运行 dataset.py 失败: {e}")


def copy_keypoints_to_outputs(repo_root: Path, outputs_processed: Path):
    """将根目录 dataset 下的 *_keypoints.npy 拷贝到 outputs/processed 保持类别层级结构。"""
    src_dataset = repo_root / 'dataset'
    if not src_dataset.exists():
        print("错误：根目录未找到 dataset 目录。")
        return 0
    
    all_npy = list_npy_files(str(src_dataset))
    if not all_npy:
        print("错误：dataset 目录下未发现 *_keypoints.npy 文件。")
        return 0
    
    count = 0
    for npy_path in all_npy:
        p = Path(npy_path)
        # 假设结构为 dataset/类别/文件_keypoints.npy
        rel = p.relative_to(src_dataset)
        dst = outputs_processed / rel
        ensure_dir(str(dst.parent))
        shutil.copy2(str(p), str(dst))
        count += 1
    print(f"已拷贝关键点文件 {count} 个到 {outputs_processed}")
    return count


def run_training(outputs_dir: Path, data_root: Path, args):
    """调用 train.py 的 main 进行训练。"""
    # 将参数组合为 Namespace 并传给 train_main
    from argparse import Namespace
    ns = Namespace(
        data_root=str(data_root),
        outputs_dir=str(outputs_dir),
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        val_ratio=args.val_ratio,
        num_frames=args.num_frames,
        num_workers=args.num_workers,
        visibility_threshold=args.visibility_threshold,
    )
    train_main(ns)


def main():
    parser = argparse.ArgumentParser(description='DMMS-GCN 端到端管线')
    parser.add_argument('--skip-preprocess', action='store_true', help='跳过 dataset.py 生成关键点')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--num-frames', type=int, default=150)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--visibility-threshold', type=float, default=None)
    args = parser.parse_args()

    repo_root = find_repo_root()
    outputs_dir = repo_root / 'DMMS-GCN' / 'outputs'
    outputs_processed = outputs_dir / 'processed'
    ensure_dir(str(outputs_processed))

    # 1) 如需则触发 dataset.py
    if not args.skip_preprocess:
        maybe_run_dataset_py(repo_root)

    # 2) 拷贝关键点到 DMMS-GCN/outputs/processed
    copied = copy_keypoints_to_outputs(repo_root, outputs_processed)
    if copied == 0:
        print("未拷贝任何文件，终止。请先确保 dataset 下有 *_keypoints.npy")
        return

    # 3) 调用训练
    run_training(outputs_dir, outputs_processed, args)


if __name__ == '__main__':
    main()