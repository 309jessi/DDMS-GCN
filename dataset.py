"""
遍历 wushu 目录下所有视频，按原有目录结构输出到 dataset 目录。
"""

import cv2
import mediapipe as mp
import numpy as np
import json
from pathlib import Path

def compute_bbox(results, frame_w, frame_h, min_visibility=0.5, margin_ratio=0.2):
    if results is None or results.pose_landmarks is None:
        return None
    xs, ys = [], []
    for lm in results.pose_landmarks.landmark:
        vis = getattr(lm, 'visibility', 1.0)
        if vis < min_visibility:
            continue
        x = int(lm.x * frame_w)
        y = int(lm.y * frame_h)
        xs.append(x)
        ys.append(y)
    if not xs or not ys:
        return None
    min_x = max(0, min(xs))
    max_x = min(frame_w - 1, max(xs))
    min_y = max(0, min(ys))
    max_y = min(frame_h - 1, max(ys))
    w = max_x - min_x
    h = max_y - min_y
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)
    min_x = max(0, min_x - mx)
    min_y = max(0, min_y - my)
    max_x = min(frame_w - 1, max_x + mx)
    max_y = min(frame_h - 1, max_y + my)
    return [float(min_x), float(min_y), float(max_x), float(max_y)]


def _convert_to_numpy(keypoints_data):
    """将关键点数据转换为 NumPy 数组格式"""
    num_frames = len(keypoints_data['frames'])
    num_keypoints = 33  # MediaPipe Pose 有 33 个关键点
    keypoints_array = np.zeros((num_frames, num_keypoints, 4))
    for frame_idx, frame in enumerate(keypoints_data['frames']):
        if frame['landmarks']:
            for landmark in frame['landmarks']:
                kp_idx = landmark['id']
                keypoints_array[frame_idx, kp_idx] = [
                    landmark['x'], landmark['y'], landmark['z'], landmark['visibility']
                ]
    return keypoints_array


def process_video(video_path: Path, wushu_root: Path, out_root: Path):
    """骨架绘制与裁剪逻辑处理单个视频，并保存关键点数据"""
    # 输出目录：dataset/相对wushu的子目录
    rel_parent = video_path.parent.relative_to(wushu_root)
    out_dir = out_root / rel_parent
    out_dir.mkdir(parents=True, exist_ok=True)

    skeleton_out_path = out_dir / f"{video_path.stem}_skeleton.mp4"
    json_out_path = out_dir / f"{video_path.stem}_keypoints.json"
    npy_out_path = out_dir / f"{video_path.stem}_keypoints.npy"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        print("读取 FPS 失败，使用默认 25")
        fps = 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    out = None
    target_w = None
    target_h = None
    last_bbox = None
    alpha = 0.7
    no_bbox_frames = 0
    fallback_after_frames = 60

    keypoints_data = {
        'video_info': {
            'filename': video_path.stem,
            'fps': int(fps),
            'width': width,
            'height': height,
            'total_frames': total_frames
        },
        'frames': []
    }

    frame_idx = 0
    print(f"开始处理: {video_path} -> {skeleton_out_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        # 骨架黑底
        skeleton_frame = np.zeros_like(frame)
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                skeleton_frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

        # 关键点数据
        frame_data = {
            'frame_id': frame_idx,
            'timestamp': frame_idx / fps,
            'landmarks': []
        }
        if results.pose_landmarks:
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                frame_data['landmarks'].append({
                    'id': idx,
                    'name': mp_pose.PoseLandmark(idx).name,
                    'x': float(landmark.x),
                    'y': float(landmark.y),
                    'z': float(landmark.z),
                    'visibility': float(landmark.visibility)
                })
        keypoints_data['frames'].append(frame_data)

        h, w = frame.shape[:2]
        bbox_curr = compute_bbox(results, w, h)
        if bbox_curr is not None:
            if last_bbox is not None:
                last_bbox = [alpha * last_bbox[i] + (1 - alpha) * bbox_curr[i] for i in range(4)]
            else:
                last_bbox = bbox_curr
            no_bbox_frames = 0
        else:
            no_bbox_frames += 1

        crop_to_write = None
        if last_bbox is not None:
            x1 = max(0, min(w - 1, int(round(last_bbox[0]))))
            y1 = max(0, min(h - 1, int(round(last_bbox[1]))))
            x2 = max(0, min(w - 1, int(round(last_bbox[2]))))
            y2 = max(0, min(h - 1, int(round(last_bbox[3]))))
            if x2 > x1 and y2 > y1:
                crop = skeleton_frame[y1:y2, x1:x2]
                ch, cw = crop.shape[:2]
                if ch > 0 and cw > 0:
                    if out is None and target_w is None and target_h is None:
                        target_w, target_h = cw, ch
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        out = cv2.VideoWriter(str(skeleton_out_path), fourcc, fps, (target_w, target_h))
                        if not out.isOpened():
                            print("mp4v 初始化失败，尝试 avc1 编码器")
                            fourcc = cv2.VideoWriter_fourcc(*'avc1')
                            out = cv2.VideoWriter(str(skeleton_out_path), fourcc, fps, (target_w, target_h))
                        if not out.isOpened():
                            print("写入器初始化失败，请检查编码器或文件权限")
                            cap.release()
                            pose.close()
                            return
                        print(f"裁剪输出: {skeleton_out_path}, 尺寸: {target_w}x{target_h}, FPS: {fps}")
                    if target_w is not None and target_h is not None:
                        if cw != target_w or ch != target_h:
                            crop = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                    crop_to_write = crop

        if out is None and (last_bbox is None) and (no_bbox_frames >= fallback_after_frames):
            target_w, target_h = w, h
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(skeleton_out_path), fourcc, fps, (target_w, target_h))
            if not out.isOpened():
                print("mp4v 初始化失败，尝试 avc1 编码器")
                fourcc = cv2.VideoWriter_fourcc(*'avc1')
                out = cv2.VideoWriter(str(skeleton_out_path), fourcc, fps, (target_w, target_h))
            if not out.isOpened():
                print("写入器初始化失败，请检查编码器或文件权限")
                cap.release()
                pose.close()
                return
            print(f"未检测到关键点，回退整帧输出: {skeleton_out_path}, 尺寸: {target_w}x{target_h}, FPS: {fps}")

        if out is not None:
            if crop_to_write is not None:
                out.write(crop_to_write)
            else:
                frame_to_write = skeleton_frame
                fh, fw = frame_to_write.shape[:2]
                if fw != target_w or fh != target_h:
                    frame_to_write = cv2.resize(frame_to_write, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                out.write(frame_to_write)

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"进度: {frame_idx}/{total_frames} ({frame_idx/total_frames*100:.1f}%)")

    cap.release()
    if out is not None:
        out.release()
    pose.close()

    # 保存关键点数据
    with open(json_out_path, 'w', encoding='utf-8') as f:
        json.dump(keypoints_data, f, indent=2, ensure_ascii=False)
    np.save(npy_out_path, _convert_to_numpy(keypoints_data))

    print(f"完成: {skeleton_out_path}\nJSON: {json_out_path}\nNPY:  {npy_out_path}")


def traverse_wushu_and_generate():
    root = Path(__file__).parent
    wushu_root = root / 'wushu'
    dataset_root = root / 'dataset'
    dataset_root.mkdir(parents=True, exist_ok=True)

    videos = list(wushu_root.rglob('*.mp4'))
    if not videos:
        print(f"未在 {wushu_root} 找到 mp4 视频")
        return

    print(f"共找到 {len(videos)} 个视频，开始处理……")
    for vp in videos:
        try:
            process_video(vp, wushu_root, dataset_root)
        except Exception as e:
            print(f"处理失败: {vp} -> {e}")


if __name__ == '__main__':
    traverse_wushu_and_generate()