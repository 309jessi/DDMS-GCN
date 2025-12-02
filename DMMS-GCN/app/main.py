import argparse
from pathlib import Path
from .classifier import WushuClassifier

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', type=str, default=None)
    p.add_argument('--npy', type=str, default=None)
    p.add_argument('--checkpoint', type=str, default=str(Path('outputs/checkpoints/wushunet_best.pth')))
    p.add_argument('--label-map', type=str, default=str(Path('outputs/processed/label_map.json')))
    p.add_argument('--num-frames', type=int, default=150)
    p.add_argument('--visibility-threshold', type=float, default=None)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--topk', type=int, default=5)
    args = p.parse_args()
    clf = WushuClassifier(args.checkpoint, args.label_map, num_frames=args.num_frames, device=args.device)
    if args.npy:
        res = clf.classify_npy(args.npy, visibility_threshold=args.visibility_threshold, topk=args.topk)
    elif args.video:
        res = clf.classify_video(args.video, visibility_threshold=args.visibility_threshold, topk=args.topk)
    else:
        raise RuntimeError('需要 --video 或 --npy')
    print(res)

if __name__ == '__main__':
    main()