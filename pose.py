import cv2
import mediapipe as mp
import numpy as np

# ----------------------------
# 配置：仅使用躯干+四肢关键点（ID 11~32）
# ----------------------------
BODY_KEYPOINT_IDS = list(range(11, 33))  # 22 个点：肩、肘、腕、髋、膝、踝、脚等

# 自定义连接线（仅包含 BODY_KEYPOINT_IDS 中的点）
# 来自 MediaPipe 官方 POSE_CONNECTIONS，但过滤掉涉及头部的连接
POSE_CONNECTIONS = mp.solutions.pose.POSE_CONNECTIONS
BODY_CONNECTIONS = [
    (a, b) for (a, b) in POSE_CONNECTIONS
    if a in BODY_KEYPOINT_IDS and b in BODY_KEYPOINT_IDS
]

# ----------------------------
# 初始化 MediaPipe Pose
# ----------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,          # 0: fastest, 2: most accurate
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ----------------------------
# 打开视频（可替换为摄像头 0）
# ----------------------------
video_path = 'wushu/TaiChi/TaiChi-002.mp4'  # ←←← 请替换为你的视频路径
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Cannot open video {video_path}")
    exit()

# ----------------------------
# 主循环
# ----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read frame.")
        break

    # 转为 RGB（MediaPipe 要求）
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    # 创建一个用于绘制关键点的副本
    annotated_frame = frame.copy()

    if results.pose_landmarks:
        # 提取全部 33 个关键点
        all_landmarks = []
        for lm in results.pose_landmarks.landmark:
            all_landmarks.append([lm.x, lm.y, lm.z, lm.visibility])
        all_landmarks = np.array(all_landmarks)  # shape: (33, 4)

        # 仅保留躯干+四肢关键点（ID 11~32）
        body_landmarks = all_landmarks[BODY_KEYPOINT_IDS]  # shape: (22, 4)
        print("Body landmarks shape:", body_landmarks.shape)  # 可注释掉以提升速度

        # ------------------------
        # 可视化：仅绘制 body 关键点和连接
        # ------------------------
        # 绘制连接线
        for connection in BODY_CONNECTIONS:
            start_idx, end_idx = connection
            # 转为相对于 BODY_KEYPOINT_IDS 的索引
            start_in_body = BODY_KEYPOINT_IDS.index(start_idx)
            end_in_body = BODY_KEYPOINT_IDS.index(end_idx)

            start_lm = body_landmarks[start_in_body]
            end_lm = body_landmarks[end_in_body]

            # 检查 visibility
            if start_lm[3] > 0.5 and end_lm[3] > 0.5:
                h, w, _ = frame.shape
                x1, y1 = int(start_lm[0] * w), int(start_lm[1] * h)
                x2, y2 = int(end_lm[0] * w), int(end_lm[1] * h)
                cv2.line(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 绘制关键点
        for i, lm in enumerate(body_landmarks):
            if lm[3] > 0.5:  # visibility
                h, w, _ = frame.shape
                x, y = int(lm[0] * w), int(lm[1] * h)
                cv2.circle(annotated_frame, (x, y), 5, (255, 0, 0), -1)

        # 此时 body_landmarks 可送入你的分类模型
        # 格式: (22, 4) → [x_norm, y_norm, z_rel, visibility]

    # 显示结果
    cv2.imshow('Wushu Pose (Body Only)', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------------------
# 释放资源
# ----------------------------
cap.release()
cv2.destroyAllWindows()
pose.close()