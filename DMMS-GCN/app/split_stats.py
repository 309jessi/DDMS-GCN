import json
import random
from pathlib import Path

def discover(processed_dir):
    classes = []
    by_class_files = {}
    for d in sorted(Path(processed_dir).iterdir()):
        if d.is_dir():
            cls = d.name
            classes.append(cls)
            files = sorted(d.glob('*_keypoints.npy'))
            by_class_files[cls] = [str(f) for f in files]
    return classes, by_class_files

def group_by_video_id(files):
    groups = {}
    for p in files:
        b = Path(p).stem
        vid = b.replace('_keypoints','')
        groups.setdefault(vid, []).append(p)
    return groups

def stratified_video_split(by_class_files, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    random.seed(seed)
    split = {'train': [], 'val': [], 'test': []}
    per_class_counts = {'train': {}, 'val': {}, 'test': {}}
    for cls, files in by_class_files.items():
        groups = group_by_video_id(files)
        vids = list(groups.keys())
        random.shuffle(vids)
        n = len(vids)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_test = 0
        if n_train + n_val + n_test < n:
            n_train = n_train + (n - (n_train + n_val + n_test))
        train_vids = vids[:n_train]
        val_vids = vids[n_train:n_train+n_val]
        test_vids = vids[n_train+n_val:]
        for v in train_vids:
            split['train'].extend([(p, cls) for p in groups[v]])
        for v in val_vids:
            split['val'].extend([(p, cls) for p in groups[v]])
        for v in test_vids:
            split['test'].extend([(p, cls) for p in groups[v]])
        per_class_counts['train'][cls] = sum(len(groups[v]) for v in train_vids)
        per_class_counts['val'][cls] = sum(len(groups[v]) for v in val_vids)
        per_class_counts['test'][cls] = sum(len(groups[v]) for v in test_vids)
    return split, per_class_counts

def main():
    root = Path(__file__).resolve().parents[1]
    processed = root / 'outputs' / 'processed'
    classes, by_class_files = discover(processed)
    split, per_class_counts = stratified_video_split(by_class_files, 0.8, 0.1, 0.1)
    train_n = len(split['train'])
    val_n = len(split['val'])
    test_n = len(split['test'])
    print(f'Training samples: {train_n}')
    print(f'Validation samples: {val_n}')
    print(f'Test samples: {test_n}')
    out_dir = root / 'outputs' / 'stats'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'split_stats.json', 'w', encoding='utf-8') as f:
        json.dump({
            'classes': classes,
            'counts': {'train': train_n, 'val': val_n, 'test': test_n},
            'per_class': per_class_counts
        }, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    main()