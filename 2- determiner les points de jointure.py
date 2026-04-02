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

POSE_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,7), (0,4), (4,5), (5,6), (6,8), (9,10), (11,12), 
    (11,13), (13,15), (15,17), (15,19), (15,21), (17,19), (12,14), (14,16), 
    (16,18), (16,20), (16,22), (18,20), (11,23), (12,24), (23,24), (23,25), 
    (24,26), (25,27), (26,28), (27,29), (28,30), (29,31), (30,32), (27,31), (28,32)
]

def draw_custom_pose(image, result):
    """Dessin du squelette en OpenCV pur"""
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
        if not ret:
            print("Impossible de lire la webcam.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC)) or frame_index * 33
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # Afficher les coordonnées des points clés dans la console
        if result.pose_landmarks:
            lms = result.pose_landmarks[0]
            print(f"Épaule gauche : ({lms[11].x:.3f}, {lms[11].y:.3f}) | "
                  f"Coude gauche  : ({lms[13].x:.3f}, {lms[13].y:.3f}) | "
                  f"Poignet gauche: ({lms[15].x:.3f}, {lms[15].y:.3f})")

        annotated_bgr = draw_custom_pose(frame, result)
        cv2.imshow('Points de jointure - Appuyez sur Q', annotated_bgr)
        frame_index += 1

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# Lister tous les points de jointure disponibles
print("\n=== Points de pose disponibles (index : nom) ===")
pose_landmarks_names = [
    "NOSE","LEFT_EYE_INNER","LEFT_EYE","LEFT_EYE_OUTER","RIGHT_EYE_INNER",
    "RIGHT_EYE","RIGHT_EYE_OUTER","LEFT_EAR","RIGHT_EAR","MOUTH_LEFT",
    "MOUTH_RIGHT","LEFT_SHOULDER","RIGHT_SHOULDER","LEFT_ELBOW","RIGHT_ELBOW",
    "LEFT_WRIST","RIGHT_WRIST","LEFT_PINKY","RIGHT_PINKY","LEFT_INDEX",
    "RIGHT_INDEX","LEFT_THUMB","RIGHT_THUMB","LEFT_HIP","RIGHT_HIP",
    "LEFT_KNEE","RIGHT_KNEE","LEFT_ANKLE","RIGHT_ANKLE","LEFT_HEEL",
    "RIGHT_HEEL","LEFT_FOOT_INDEX","RIGHT_FOOT_INDEX"
]
for i, name in enumerate(pose_landmarks_names):
    print(f"  {i:2d} : {name}")