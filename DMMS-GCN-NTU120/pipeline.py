# pipeline.py
# NTU RGB+D 端到端管线：
# 1) 将 nturgb+d_skeletons 文本解析为 .skeleton.npy 到 DMMS-GCN-NTU/outputs/processed/raw_npy
# 2) 在该目录上运行训练与评估，所有产物在 DMMS-GCN-NTU/outputs 内保存

import argparse
import os
import sys
import subprocess
from pathlib import Path
import shutil

from utils import ensure_dir
from train import main as train_main


def find_repo_root() -> Path:
    # 本文件在 DMMS-GCN-NTU/ 下，根目录即其自身目录
    return Path(__file__).resolve().parent

def run_txt2npy(ntu_skeleton_dir: Path, save_dir: Path) -> None:
    """运行 Python/txt2npy.py 将 NTU skeleton 文本转为 .skeleton.npy。"""
    ensure_dir(str(save_dir))
    parser_path = find_repo_root() / 'Python' / 'txt2npy.py'
    if not parser_path.exists():
        print(f"错误：未找到解析脚本 {parser_path}")
        return
    cmd = [
        sys.executable,
        str(parser_path),
        '--input', str(ntu_skeleton_dir),
        '--output', str(save_dir)
    ]
    if os.environ.get('NTU_SETUP_RANGE'):
        cmd.extend(['--setup-range', os.environ['NTU_SETUP_RANGE']])
    print(f"开始解析NTU skeleton: 输入 {ntu_skeleton_dir} -> 输出 {save_dir}")
    try:
        subprocess.run(cmd, check=True)
        print("txt2npy.py 解析完成。")
    except subprocess.CalledProcessError as e:
        print(f"运行 txt2npy.py 失败: {e}")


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
        dataset_type='ntu'
    )
    train_main(ns)


def main():
    parser = argparse.ArgumentParser(description='DMMS-GCN-NTU 端到端管线')
    parser.add_argument('--skip-preprocess', action='store_true', help='跳过NTU skeleton文本解析')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--num-frames', type=int, default=150)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--visibility-threshold', type=float, default=None)
    # 默认指向工作根目录的 nturgb+d_skeletons
    default_ntu_dir = Path(__file__).resolve().parent.parent / 'nturgb+d_skeletons'
    parser.add_argument('--ntu-skeleton-dir', type=str, default=str(default_ntu_dir), help='NTU skeleton 文本目录')
    # 可选：限制解析的S编号范围，形如 1-17；也可通过环境变量 NTU_SETUP_RANGE 传入
    parser.add_argument('--setup-range', type=str, default='', help='解析的S编号范围，例如 "1-3"')
    args = parser.parse_args()

    repo_root = find_repo_root()
    outputs_dir = repo_root / 'outputs'
    outputs_processed = outputs_dir / 'processed'
    outputs_raw = outputs_processed / 'raw_npy'
    ensure_dir(str(outputs_processed))
    ensure_dir(str(outputs_raw))

    # 1) 如需则解析 NTU skeleton 文本到 .skeleton.npy
    if not args.skip_preprocess:
        # 将范围传递给环境变量以简化命令拼接
        if args.setup_range:
            os.environ['NTU_SETUP_RANGE'] = args.setup_range
        run_txt2npy(Path(args.ntu_skeleton_dir), outputs_raw)

    # 2) 训练（data_root 指向 raw_npy）
    run_training(outputs_dir, outputs_raw, args)


if __name__ == '__main__':
    main()