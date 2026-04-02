import cv2
import mediapipe as mp
import numpy as np
import os, urllib.request

# ── Télécharger le modèle si absent ─────────────────────────────────────────
MODEL_PATH = "pose_landmarker_full.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

if not os.path.exists(MODEL_PATH):
    print("Téléchargement du modèle pose_landmarker_full.task ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Modèle téléchargé !")

# ── Imports MediaPipe Tasks ────────────────────────────────────────────────
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

# Connexions du corps (33 points clés)
POSE_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,7), (0,4), (4,5), (5,6), (6,8), (9,10), (11,12), 
    (11,13), (13,15), (15,17), (15,19), (15,21), (17,19), (12,14), (14,16), 
    (16,18), (16,20), (16,22), (18,20), (11,23), (12,24), (23,24), (23,25), 
    (24,26), (25,27), (26,28), (27,29), (28,30), (29,31), (30,32), (27,31), (28,32)
]

def draw_custom_pose(image, result):
    """Dessine le squelette avec OpenCV pur (sans mp.solutions)."""
    annotated = image.copy()
    if not result.pose_landmarks:
        return annotated
        
    h, w, _ = annotated.shape
    for pose in result.pose_landmarks:
        # 1. Dessiner les points (landmarks)
        for lm in pose:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(annotated, (x, y), 4, (245, 117, 66), -1)
            
        # 2. Dessiner les lignes (connexions)
        for connection in POSE_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(pose) and end_idx < len(pose):
                lm_start = pose[start_idx]
                lm_end = pose[end_idx]
                
                # S'assurer que les points sont raisonnablement visibles avant de dessiner
                if lm_start.visibility > 0.5 and lm_end.visibility > 0.5:
                    pt1 = (int(lm_start.x * w), int(lm_start.y * h))
                    pt2 = (int(lm_end.x * w), int(lm_end.y * h))
                    cv2.line(annotated, pt1, pt2, (245, 66, 230), 2)
                    
    return annotated

# ── Configuration du détecteur ───────────────────────────────────────────────
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=RunningMode.VIDEO
)

# ── Capture vidéo ────────────────────────────────────────────────────────────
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

        # Dessin personnalisé
        annotated_bgr = draw_custom_pose(frame, result)
        
        cv2.imshow('Mediapipe Feed - Appuyez sur Q pour quitter', annotated_bgr)
        frame_index += 1

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()