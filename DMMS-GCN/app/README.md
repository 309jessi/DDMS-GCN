# 移动端部署管线

- 视频输入，使用 MediaPipe 提取骨架关键点，转为 (T,33,4)
- 关键点转换为三流特征 (J,B,M) -> (C=9,T,V)
- 加载训练好的 WushuNet 权重，输出分类结果与 Top-K
- 支持导出 TorchScript 模型以便移动端集成

## 使用

- 分类：

  - `python app/main.py --npy outputs/processed/WingChun/WingChun-001_keypoints.npy`
  - 或 `python app/main.py --video path/to/video.mp4`
  - python -m app.main --video path/to/video.mp4 --checkpoint outputs/checkpoints/wushunet_best.pth --label-map outputs/processed/label_map.json
  - 可选参数：`--checkpoint` `--label-map` `--num-frames` `--visibility-threshold` `--topk`
- 导出 TorchScript：

  - `python app/export.py --checkpoint outputs/checkpoints/wushunet_best.pth --out app/wushunet_ts.pt`

生成的 `app/wushunet_ts.pt` 可通过 PyTorch Mobile 或其他前端加载。
