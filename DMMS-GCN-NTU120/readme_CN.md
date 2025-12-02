数据处理：
python Python/txt2npy.py --input ..\nturgbd_skeletons_s018_to_s032  --output outputs\processed\raw_npy

训练脚本
python train.py --data-root ./outputs/processed/raw_npy --outputs-dir ./outputs --dataset-type ntu --epochs 80 --batch-size 32 --num-workers 0 --label-smoothing 0.1 --dropout 0.4 --weight-decay 3e-4
