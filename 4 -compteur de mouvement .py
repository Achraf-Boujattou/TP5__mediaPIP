import cv2
import mediapipe as mp
import numpy as np
import os, urllib.request

# ── Télécharger le modèle si absent ─────────────────────────────────────────
MODEL_PATH = "pose_landmarker_full.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

if not os.path.exists(MODEL_PATH):
    print("Téléchargement du modèle ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Modèle téléchargé !")

# ── Import API ────────────────────────────────────────────────
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

IDX_LEFT_SHOULDER = 11
IDX_LEFT_ELBOW    = 13
IDX_LEFT_WRIST    = 15

POSE_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,7), (0,4), (4,5), (5,6), (6,8), (9,10), (11,12), 
    (11,13), (13,15), (15,17), (15,19), (15,21), (17,19), (12,14), (14,16), 
    (16,18), (16,20), (16,22), (18,20), (11,23), (12,24), (23,24), (23,25), 
    (24,26), (25,27), (26,28), (27,29), (28,30), (29,31), (30,32), (27,31), (28,32)
]

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0: angle = 360 - angle
    return angle

def draw_custom_pose(image, result):
    """Dessin en OpenCV pur"""
    annotated = image.copy()
    if not result.pose_landmarks:
        return annotated
    h, w, _ = annotated.shape
    for pose in result.pose_landmarks:
        for lm in pose:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(annotated, (x, y), 4, (245, 117, 66), -1)
        for connection in POSE_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(pose) and end_idx < len(pose):
                lm_start = pose[start_idx]
                lm_end = pose[end_idx]
                if lm_start.visibility > 0.5 and lm_end.visibility > 0.5:
                    pt1 = (int(lm_start.x * w), int(lm_start.y * h))
                    pt2 = (int(lm_end.x * w), int(lm_end.y * h))
                    cv2.line(annotated, pt1, pt2, (245, 66, 230), 2)
    return annotated

compteur = 0
stage    = None

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=RunningMode.VIDEO
)

cap = cv2.VideoCapture(0)
frame_index = 0

with PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC)) or frame_index * 33
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        annotated_bgr = draw_custom_pose(frame, result)
        h, w = annotated_bgr.shape[:2]

        if result.pose_landmarks:
            try:
                lms = result.pose_landmarks[0]
                shoulder = [lms[IDX_LEFT_SHOULDER].x, lms[IDX_LEFT_SHOULDER].y]
                elbow    = [lms[IDX_LEFT_ELBOW].x,    lms[IDX_LEFT_ELBOW].y]
                wrist    = [lms[IDX_LEFT_WRIST].x,    lms[IDX_LEFT_WRIST].y]

                angle = calculate_angle(shoulder, elbow, wrist)
                elbow_px = tuple(np.multiply(elbow, [w, h]).astype(int))
                cv2.putText(
                    annotated_bgr, f"{angle:.1f}", elbow_px,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA
                )

                if angle > 160:
                    stage = "down"
                if angle < 30 and stage == "down":
                    stage = "up"
                    compteur += 1

            except Exception:
                pass

        # Panneau d'affichage
        cv2.rectangle(annotated_bgr, (0, 0), (230, 80), (245, 117, 16), -1)
        cv2.putText(annotated_bgr, 'REPS', (15, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(annotated_bgr, str(compteur), (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)
        
        cv2.putText(annotated_bgr, 'STAGE', (80, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(annotated_bgr, stage if stage else '-', (75, 68), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Compteur - Appuyez sur Q pour quitter', annotated_bgr)
        frame_index += 1

        if cv2.waitKey(10) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()