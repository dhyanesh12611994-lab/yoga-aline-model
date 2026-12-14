import cv2, joblib
import pandas as pd
import mediapipe as mp
from collections import deque, Counter
from features import raw_features, make_invariant, FEATURE_COLS

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

model = joblib.load("pose_model.joblib")
history = deque(maxlen=10)          # last 10 predictions, for smoothing
MIN_CONFIDENCE = 0.60

cap = cv2.VideoCapture(0)
print("Press Q or ESC to quit.")

with mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]

        # Process the ORIGINAL frame (not mirrored), same as training images
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        text, color = "No person detected", (0, 0, 255)

        if res.pose_landmarks:
            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            raw = raw_features(res.pose_landmarks.landmark, w, h)
            X = pd.DataFrame([make_invariant(raw)])[FEATURE_COLS]

            probs = model.predict_proba(X)[0]
            best = probs.argmax()
            history.append(model.classes_[best] if probs[best] >= MIN_CONFIDENCE else "unsure")

            label, count = Counter(history).most_common(1)[0]
            text = f"{label} ({probs[best]*100:.0f}%)"
            color = (0, 255, 0) if label != "unsure" else (0, 255, 255)

        display = cv2.flip(frame, 1)          # mirror only for display
        cv2.putText(display, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("Pose Prediction", display)

        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

cap.release()
cv2.destroyAllWindows()