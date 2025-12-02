import argparse
import torch
from graph import WushuGraph
from model import WushuNet

def export_torchscript(checkpoint_path: str, out_path: str, num_frames: int = 150, num_classes: int = None):
    g = WushuGraph()
    if num_classes is None:
        import json
        with open('outputs/processed/label_map.json','r',encoding='utf-8') as f:
            lm = json.load(f)
        num_classes = len(lm)
    m = WushuNet(in_channels=9, num_classes=num_classes, graph_args={'layout':'mediapipe','strategy':'spatial','graph':g}, edge_importance_weighting=True)
    sd = torch.load(checkpoint_path, map_location='cpu')
    m.load_state_dict(sd)
    m.eval()
    x = torch.randn(1, 9, num_frames, g.num_node)
    ts = torch.jit.trace(m, x)
    ts.save(out_path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, default='outputs/checkpoints/wushunet_best.pth')
    p.add_argument('--out', type=str, default='app/wushunet_ts.pt')
    p.add_argument('--num-frames', type=int, default=150)
    p.add_argument('--num-classes', type=int, default=None)
    args = p.parse_args()
    export_torchscript(args.checkpoint, args.out, num_frames=args.num_frames, num_classes=args.num_classes)
    print(args.out)

if __name__ == '__main__':
    main()