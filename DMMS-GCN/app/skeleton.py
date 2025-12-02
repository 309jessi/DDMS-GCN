import cv2
import mediapipe as mp
import numpy as np

def extract_keypoints_from_video(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        landmarks = []
        if results.pose_landmarks:
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                landmarks.append([float(landmark.x), float(landmark.y), float(landmark.z), float(landmark.visibility)])
        frames.append(landmarks)
    cap.release()
    pose.close()
    num_frames = len(frames)
    num_keypoints = 33
    arr = np.zeros((num_frames, num_keypoints, 4), dtype=np.float32)
    for t, lms in enumerate(frames):
        for i, vals in enumerate(lms):
            if i < num_keypoints:
                arr[t, i] = vals
    return arr