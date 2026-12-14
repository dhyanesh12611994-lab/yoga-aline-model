# features.py
import math
import numpy as np
import mediapipe as mp

L = mp.solutions.pose.PoseLandmark

FEATURE_COLS = [
    "knee_max", "knee_min", "knee_diff",
    "elbow_max", "elbow_min", "elbow_diff",
    "shoulder_max", "shoulder_min",
    "hip_max", "hip_min",
    "torso_lean", "hip_tilt",
    "vis_knee_min", "vis_ankle_min",
]

def angle_2d(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

def raw_features(lm, w, h):
    """Left/right angles from MediaPipe landmarks (pixel-scaled)."""
    def xy(p):
        return [lm[p].x * w, lm[p].y * h]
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

def make_invariant(r):
    """Left/right-invariant features: 'larger' and 'smaller' angle per joint pair."""
    f = {}
    for name, l, rr in [("knee", "l_knee", "r_knee"),
                        ("elbow", "l_elbow", "r_elbow"),
                        ("shoulder", "l_shoulder", "r_shoulder"),
                        ("hip", "l_hip", "r_hip")]:
        a, b = r[l], r[rr]
        f[f"{name}_max"] = max(a, b)
        f[f"{name}_min"] = min(a, b)
        if name in ("knee", "elbow"):
            f[f"{name}_diff"] = abs(a - b)
    f["torso_lean"] = r["torso_lean"]
    f["hip_tilt"] = r["hip_tilt"]
    f["vis_knee_min"] = min(r["vis_l_knee"], r["vis_r_knee"])
    f["vis_ankle_min"] = min(r["vis_l_ankle"], r["vis_r_ankle"])
    return f