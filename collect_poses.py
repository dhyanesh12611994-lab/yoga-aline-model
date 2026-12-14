"""
collect_poses.py  -  record your OWN webcam examples for a pose.

Use it to add the "other" class (standing normally, sitting, walking,
arms up, etc.) and new poses such as tadasana or utkatasana.

Run:      python collect_poses.py other
          python collect_poses.py tadasana
          python collect_poses.py utkatasana

Keys:     SPACE = start / stop recording
          Q or ESC = save and quit

Tips:     Record 300+ frames per class. For "other", keep changing what you
          do: stand relaxed, sit, bend, wave, turn around, walk, arms up.
          Make sure your whole body is visible. Run it again on another
          day / with different clothes or a friend for better results.

Output:   collected_data/<name>.csv  (new recordings are added, not overwritten)
"""
import os, sys, time
import cv2
import pandas as pd
import mediapipe as mp
from features import raw_features

if len(sys.argv) != 2:
    print("Usage: python collect_poses.py <pose_name>   e.g. other, tadasana, utkatasana")
    sys.exit(1)

name = sys.argv[1].strip().lower()
out_path = os.path.join("collected_data", f"{name}.csv")
os.makedirs("collected_data", exist_ok=True)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
session = int(time.time())
rows, recording, frame_no = [], False, 0
SAVE_EVERY = 3            # keep every 3rd frame so rows are not near-identical

cap = cv2.VideoCapture(0)
with mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))   # NOT mirrored

        if res.pose_landmarks:
            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            if recording:
                frame_no += 1
                if frame_no % SAVE_EVERY == 0:
                    r = raw_features(res.pose_landmarks.landmark, w, h)
                    r.update({"pose_name": name, "session": session, "frame": frame_no})
                    rows.append(r)

        display = cv2.flip(frame, 1)
        status = "RECORDING" if recording else "paused (press SPACE)"
        color = (0, 0, 255) if recording else (0, 255, 255)
        cv2.putText(display, f"{name}: {len(rows)} rows - {status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Collect poses", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
        elif key in (ord("q"), 27):
            break

cap.release()
cv2.destroyAllWindows()

if rows:
    new = pd.DataFrame(rows)
    if os.path.exists(out_path):
        new = pd.concat([pd.read_csv(out_path), new], ignore_index=True)
    new.to_csv(out_path, index=False)
    print(f"Saved {len(rows)} new rows -> {out_path}  (total {len(new)})")
else:
    print("Nothing recorded.")
