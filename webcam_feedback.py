# webcam_feedback.py - live multi-pose recognition + posture correction + exercise recommendations
import mediapipe as mp
import cv2, joblib
import pandas as pd
from collections import deque, Counter
from features import raw_features, make_invariant, FEATURE_COLS
from feedback import get_feedback, POSE_RULES
from recommend import recommend

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

model = joblib.load("pose_model.joblib")
pose_history = deque(maxlen=10)      # last 10 pose predictions
fb_history = deque(maxlen=10)        # last 10 feedback lists
last_pose = None
MIN_CONFIDENCE = 0.60

cap = cv2.VideoCapture(0)
print("Supported feedback poses:", ", ".join(POSE_RULES.keys()))
print("Press Q or ESC to quit.")

def put(img, text, y, color, scale=0.8):
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

with mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))   # original, not mirrored
        lines = [("No person detected", (0, 0, 255), 0.8)]

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            X = pd.DataFrame([make_invariant(raw_features(lm, w, h))])[FEATURE_COLS]
            probs = model.predict_proba(X)[0]
            best = probs.argmax()
            pose_history.append(model.classes_[best] if probs[best] >= MIN_CONFIDENCE else "unsure")
            label = Counter(pose_history).most_common(1)[0][0]

            if label != last_pose:
                fb_history.clear()
                last_pose = label

            is_yoga_pose = label in POSE_RULES
            lines = [(f"Pose: {label} ({probs[best]*100:.0f}%)",
                      (0, 255, 0) if is_yoga_pose else (0, 255, 255), 0.8)]

            if is_yoga_pose:
                fb_history.append(get_feedback(label, lm, w, h))
                counts = Counter(m for msgs in fb_history for m in set(msgs))
                stable = [m for m, c in counts.items() if c >= 6]
                good_msg = next((m for m in stable if m.startswith("Good ")), None)
                mistakes = [m for m in stable if not m.startswith("Good ")]

                if not mistakes:
                    lines.append((good_msg or f"Good {label} Pose!", (0, 255, 0), 0.8))
                    for tip in recommend([]):
                        lines.append((f"Next: {tip}", (255, 220, 120), 0.65))
                else:
                    for m in mistakes:
                        lines.append((f"Fix: {m}", (0, 165, 255), 0.75))
                    tips = list(dict.fromkeys(recommend(mistakes)))
                    lines.append(("Suggested exercises:", (255, 255, 255), 0.65))
                    for tip in tips[:3]:
                        lines.append((f" - {tip}", (255, 220, 120), 0.60))
            else:
                lines.append(("Perform Tree, Warrior II, Goddess, Plank, or Downdog", (200, 200, 200), 0.60))

        display = cv2.flip(frame, 1)                 # mirror only for display
        y = 40
        for text, color, scale in lines:
            put(display, text, y, color, scale)
            y += 32 if scale >= 0.75 else 26

        cv2.imshow("Smart Posture Monitor", display)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

cap.release()
cv2.destroyAllWindows()
