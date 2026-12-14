import os, math, cv2
import numpy as np
import pandas as pd
import mediapipe as mp

mp_pose = mp.solutions.pose
L = mp_pose.PoseLandmark

ROOT = r"C:\Users\galug\OneDrive\Desktop\Smart posture monitor\dataset kaggle\DATASET"     # <-- CHANGE THIS to the folder containing TRAIN and TEST
IMG_EXT = (".jpg", ".jpeg", ".png")

def angle_2d(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

def extract_features(lm, w, h):
    def xy(p):
        return [lm[p].x * w, lm[p].y * h]   # convert to pixels first

    f = {}
    f["l_elbow"]    = angle_2d(xy(L.LEFT_SHOULDER),  xy(L.LEFT_ELBOW),  xy(L.LEFT_WRIST))
    f["r_elbow"]    = angle_2d(xy(L.RIGHT_SHOULDER), xy(L.RIGHT_ELBOW), xy(L.RIGHT_WRIST))
    f["l_shoulder"] = angle_2d(xy(L.LEFT_ELBOW),  xy(L.LEFT_SHOULDER),  xy(L.LEFT_HIP))
    f["r_shoulder"] = angle_2d(xy(L.RIGHT_ELBOW), xy(L.RIGHT_SHOULDER), xy(L.RIGHT_HIP))
    f["l_hip"]      = angle_2d(xy(L.LEFT_SHOULDER),  xy(L.LEFT_HIP),  xy(L.LEFT_KNEE))
    f["r_hip"]      = angle_2d(xy(L.RIGHT_SHOULDER), xy(L.RIGHT_HIP), xy(L.RIGHT_KNEE))
    f["l_knee"]     = angle_2d(xy(L.LEFT_HIP),  xy(L.LEFT_KNEE),  xy(L.LEFT_ANKLE))
    f["r_knee"]     = angle_2d(xy(L.RIGHT_HIP), xy(L.RIGHT_KNEE), xy(L.RIGHT_ANKLE))

    sh = np.mean([xy(L.LEFT_SHOULDER), xy(L.RIGHT_SHOULDER)], axis=0)
    hp = np.mean([xy(L.LEFT_HIP), xy(L.RIGHT_HIP)], axis=0)
    f["torso_lean"] = abs(math.degrees(math.atan2(sh[0] - hp[0], hp[1] - sh[1])))

    lh, rh = xy(L.LEFT_HIP), xy(L.RIGHT_HIP)
    tilt = abs(math.degrees(math.atan2(rh[1] - lh[1], rh[0] - lh[0])))
    f["hip_tilt"] = min(tilt, 180 - tilt)

    for name, p in [("l_knee", L.LEFT_KNEE), ("r_knee", L.RIGHT_KNEE),
                    ("l_ankle", L.LEFT_ANKLE), ("r_ankle", L.RIGHT_ANKLE),
                    ("l_hip", L.LEFT_HIP), ("r_hip", L.RIGHT_HIP)]:
        f[f"vis_{name}"] = lm[p].visibility
    return f

rows, skipped = [], []

with mp_pose.Pose(static_image_mode=True, model_complexity=2,
                  min_detection_confidence=0.5) as pose:
    for split_dir_name in sorted(os.listdir(ROOT)):
        split_dir = os.path.join(ROOT, split_dir_name)
        split = split_dir_name.lower()
        if not os.path.isdir(split_dir) or split not in ("train", "test"):
            continue
        for pose_name in sorted(os.listdir(split_dir)):
            folder = os.path.join(split_dir, pose_name)
            if not os.path.isdir(folder):
                continue
            files = [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)]
            print(f"Processing {split}/{pose_name}: {len(files)} images")
            for fname in files:
                img = cv2.imread(os.path.join(folder, fname))
                if img is None:
                    skipped.append(fname); continue
                h, w = img.shape[:2]
                res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not res.pose_landmarks:
                    skipped.append(fname); continue

                feats = extract_features(res.pose_landmarks.landmark, w, h)
                feats["split"]     = split
                feats["pose_name"] = pose_name.lower()
                feats["label"]     = "tree" if pose_name.lower() == "tree" else "not_tree"
                feats["file"]      = fname
                rows.append(feats)

df = pd.DataFrame(rows)
df.to_csv("yoga_features.csv", index=False)

print("\n--- Counts per split and pose ---")
print(df.groupby(["split", "pose_name"]).size())
print("\nSkipped images:", len(skipped))
print("\n--- Mean angles per label ---")
print(df.groupby("label")[["l_knee", "r_knee", "torso_lean"]].mean())