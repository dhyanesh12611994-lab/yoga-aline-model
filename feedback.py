# feedback.py - rule-based posture correction for all 5 Kaggle yoga poses
#
# Thresholds are derived from the angle ranges in yoga_features.csv.
# They are heuristic starting limits assuming a clear camera view,
# not clinically validated medical thresholds.
import math
import numpy as np
from features import angle_2d, L

MIN_VISIBILITY = 0.5
MSG_VISIBLE = "Step back so your whole body is visible"

# --- Tree Pose messages ---
MSG_TREE_KNEE    = "Straighten your standing leg"
MSG_TREE_TORSO   = "Keep your body upright - do not lean"
MSG_TREE_HIPS    = "Level your hips"
MSG_TREE_LOW     = "Raise your foot higher (inner calf or thigh)"
MSG_TREE_ON_KNEE = "Move your foot off the knee joint"

# --- Warrior II messages ---
MSG_W2_FRONT_KNEE = "Bend your front knee closer to 90 degrees"
MSG_W2_BACK_LEG   = "Keep your back leg straight"
MSG_W2_ARMS       = "Raise both arms to shoulder height"
MSG_W2_TORSO      = "Keep your torso upright between your hips"

# --- Goddess Pose messages ---
MSG_GOD_SQUAT     = "Bend both knees deeper into a squat"
MSG_GOD_TORSO     = "Keep your chest lifted and torso upright"
MSG_GOD_ARMS      = "Bend elbows to cactus arms (around 90 degrees)"

# --- Plank Pose messages ---
MSG_PLANK_HIPS    = "Keep hips in line - do not sag or pike"
MSG_PLANK_KNEES   = "Straighten both knees completely"
MSG_PLANK_ELBOWS  = "Keep arms straight (or rest cleanly on forearms)"

# --- Downward Dog messages ---
MSG_DD_KNEES      = "Lengthen legs - gently straighten your knees"
MSG_DD_ARMS       = "Press through hands and straighten your arms"
MSG_DD_HIPS       = "Lift hips high into an inverted V shape"


def _pt(lm, p, w, h):
    return np.array([lm[p].x * w, lm[p].y * h])


def _visible(lm, points):
    return min(lm[p].visibility for p in points) >= MIN_VISIBILITY


def _torso_lean(lm, w, h):
    sh = (_pt(lm, L.LEFT_SHOULDER, w, h) + _pt(lm, L.RIGHT_SHOULDER, w, h)) / 2
    hp = (_pt(lm, L.LEFT_HIP, w, h) + _pt(lm, L.RIGHT_HIP, w, h)) / 2
    return abs(math.degrees(math.atan2(sh[0] - hp[0], hp[1] - sh[1])))


def tree_feedback(lm, w, h):
    need = [L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE]
    if not _visible(lm, need):
        return [MSG_VISIBLE]

    lk = angle_2d(_pt(lm, L.LEFT_HIP, w, h), _pt(lm, L.LEFT_KNEE, w, h), _pt(lm, L.LEFT_ANKLE, w, h))
    rk = angle_2d(_pt(lm, L.RIGHT_HIP, w, h), _pt(lm, L.RIGHT_KNEE, w, h), _pt(lm, L.RIGHT_ANKLE, w, h))

    if lk >= rk:
        s_hip, s_knee, s_ankle, s_angle = L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE, lk
        r_ankle = L.RIGHT_ANKLE
    else:
        s_hip, s_knee, s_ankle, s_angle = L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE, rk
        r_ankle = L.LEFT_ANKLE

    msgs = []
    if s_angle < 165:
        msgs.append(MSG_TREE_KNEE)
    if _torso_lean(lm, w, h) > 10:
        msgs.append(MSG_TREE_TORSO)

    lh, rh = _pt(lm, L.LEFT_HIP, w, h), _pt(lm, L.RIGHT_HIP, w, h)
    tilt = abs(math.degrees(math.atan2(rh[1] - lh[1], rh[0] - lh[0])))
    if min(tilt, 180 - tilt) > 15:
        msgs.append(MSG_TREE_HIPS)

    hip_y = _pt(lm, s_hip, w, h)[1]
    knee = _pt(lm, s_knee, w, h)
    ankle = _pt(lm, s_ankle, w, h)
    leg_len = abs(ankle[1] - hip_y) + 1e-9
    foot = _pt(lm, r_ankle, w, h)

    if foot[1] > hip_y + 0.75 * (ankle[1] - hip_y):
        msgs.append(MSG_TREE_LOW)
    elif abs(foot[1] - knee[1]) < 0.10 * leg_len and abs(foot[0] - knee[0]) < 0.10 * leg_len:
        msgs.append(MSG_TREE_ON_KNEE)

    return msgs or ["Good Tree Pose!"]


def warrior2_feedback(lm, w, h):
    need = [L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE,
            L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_ELBOW, L.RIGHT_ELBOW]
    if not _visible(lm, need):
        return [MSG_VISIBLE]

    lk = angle_2d(_pt(lm, L.LEFT_HIP, w, h), _pt(lm, L.LEFT_KNEE, w, h), _pt(lm, L.LEFT_ANKLE, w, h))
    rk = angle_2d(_pt(lm, L.RIGHT_HIP, w, h), _pt(lm, L.RIGHT_KNEE, w, h), _pt(lm, L.RIGHT_ANKLE, w, h))
    front_knee, back_knee = min(lk, rk), max(lk, rk)

    ls = angle_2d(_pt(lm, L.LEFT_HIP, w, h), _pt(lm, L.LEFT_SHOULDER, w, h), _pt(lm, L.LEFT_ELBOW, w, h))
    rs = angle_2d(_pt(lm, L.RIGHT_HIP, w, h), _pt(lm, L.RIGHT_SHOULDER, w, h), _pt(lm, L.RIGHT_ELBOW, w, h))

    msgs = []
    if front_knee > 130:
        msgs.append(MSG_W2_FRONT_KNEE)
    if back_knee < 160:
        msgs.append(MSG_W2_BACK_LEG)
    if min(ls, rs) < 70:
        msgs.append(MSG_W2_ARMS)
    if _torso_lean(lm, w, h) > 12:
        msgs.append(MSG_W2_TORSO)

    return msgs or ["Good Warrior II Pose!"]


def goddess_feedback(lm, w, h):
    need = [L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_KNEE, L.RIGHT_KNEE, L.LEFT_ANKLE, L.RIGHT_ANKLE,
            L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_ELBOW, L.RIGHT_ELBOW, L.LEFT_WRIST, L.RIGHT_WRIST]
    if not _visible(lm, need):
        return [MSG_VISIBLE]

    lk = angle_2d(_pt(lm, L.LEFT_HIP, w, h), _pt(lm, L.LEFT_KNEE, w, h), _pt(lm, L.LEFT_ANKLE, w, h))
    rk = angle_2d(_pt(lm, L.RIGHT_HIP, w, h), _pt(lm, L.RIGHT_KNEE, w, h), _pt(lm, L.RIGHT_ANKLE, w, h))
    le = angle_2d(_pt(lm, L.LEFT_SHOULDER, w, h), _pt(lm, L.LEFT_ELBOW, w, h), _pt(lm, L.LEFT_WRIST, w, h))
    re = angle_2d(_pt(lm, L.RIGHT_SHOULDER, w, h), _pt(lm, L.RIGHT_ELBOW, w, h), _pt(lm, L.RIGHT_WRIST, w, h))

    msgs = []
    if max(lk, rk) > 135:
        msgs.append(MSG_GOD_SQUAT)
    if _torso_lean(lm, w, h) > 12:
        msgs.append(MSG_GOD_TORSO)
    if max(le, re) > 140:
        msgs.append(MSG_GOD_ARMS)

    return msgs or ["Good Goddess Pose!"]


def plank_feedback(lm, w, h):
    # Side view: check the side facing the camera (higher visibility)
    left_vis = lm[L.LEFT_SHOULDER].visibility + lm[L.LEFT_HIP].visibility + lm[L.LEFT_ANKLE].visibility
    right_vis = lm[L.RIGHT_SHOULDER].visibility + lm[L.RIGHT_HIP].visibility + lm[L.RIGHT_ANKLE].visibility

    if left_vis >= right_vis:
        sh, el, wr, hp, kn, an = L.LEFT_SHOULDER, L.LEFT_ELBOW, L.LEFT_WRIST, L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE
    else:
        sh, el, wr, hp, kn, an = L.RIGHT_SHOULDER, L.RIGHT_ELBOW, L.RIGHT_WRIST, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE

    if not _visible(lm, [sh, hp, kn, an]):
        return [MSG_VISIBLE]

    hip_angle = angle_2d(_pt(lm, sh, w, h), _pt(lm, hp, w, h), _pt(lm, an, w, h))
    knee_angle = angle_2d(_pt(lm, hp, w, h), _pt(lm, kn, w, h), _pt(lm, an, w, h))
    elbow_angle = angle_2d(_pt(lm, sh, w, h), _pt(lm, el, w, h), _pt(lm, wr, w, h))

    msgs = []
    if hip_angle < 155:
        msgs.append(MSG_PLANK_HIPS)
    if knee_angle < 160:
        msgs.append(MSG_PLANK_KNEES)
    if 115 < elbow_angle < 155:
        msgs.append(MSG_PLANK_ELBOWS)

    return msgs or ["Good Plank Pose!"]


def downdog_feedback(lm, w, h):
    left_vis = lm[L.LEFT_SHOULDER].visibility + lm[L.LEFT_HIP].visibility + lm[L.LEFT_ANKLE].visibility
    right_vis = lm[L.RIGHT_SHOULDER].visibility + lm[L.RIGHT_HIP].visibility + lm[L.RIGHT_ANKLE].visibility

    if left_vis >= right_vis:
        sh, el, wr, hp, kn, an = L.LEFT_SHOULDER, L.LEFT_ELBOW, L.LEFT_WRIST, L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE
    else:
        sh, el, wr, hp, kn, an = L.RIGHT_SHOULDER, L.RIGHT_ELBOW, L.RIGHT_WRIST, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE

    if not _visible(lm, [sh, hp, kn, an]):
        return [MSG_VISIBLE]

    hip_angle = angle_2d(_pt(lm, sh, w, h), _pt(lm, hp, w, h), _pt(lm, an, w, h))
    knee_angle = angle_2d(_pt(lm, hp, w, h), _pt(lm, kn, w, h), _pt(lm, an, w, h))
    elbow_angle = angle_2d(_pt(lm, sh, w, h), _pt(lm, el, w, h), _pt(lm, wr, w, h))

    msgs = []
    if knee_angle < 155:
        msgs.append(MSG_DD_KNEES)
    if elbow_angle < 150:
        msgs.append(MSG_DD_ARMS)
    if hip_angle > 110:
        msgs.append(MSG_DD_HIPS)

    return msgs or ["Good Downward Dog Pose!"]


POSE_RULES = {
    "tree": tree_feedback,
    "warrior2": warrior2_feedback,
    "goddess": goddess_feedback,
    "plank": plank_feedback,
    "downdog": downdog_feedback,
}


def get_feedback(pose_name, lm, w, h):
    """Dispatch posture feedback to the rule set matching pose_name."""
    fn = POSE_RULES.get(pose_name)
    if fn is None:
        return []
    return fn(lm, w, h)
