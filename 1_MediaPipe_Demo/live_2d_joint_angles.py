# """
# Joint angle capture (elbows and knees) using MediaPipe Pose - 2D angles only.

# Workflow: press SPACE -> 5 s "get ready" countdown -> 10 samples, one per
# second -> summary printed in the terminal. Press Q or ESC to exit.

# Tips for accurate angles:
#   * Keep the camera square-on at about chest height, full body in view.
#   * Front view for sideways movements, side view for forward/backward bends.
#   * Stand 2-3 m from the camera in good light.
# """

import time

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# ---------------- settings ----------------
VISIBILITY_THRESHOLD = 0.8   # all 3 landmarks of a joint must reach this
COUNTDOWN_SECONDS = 5        # time to get into position after pressing SPACE
NUM_SAMPLES = 10             # number of samples to collect
SAMPLE_INTERVAL = 1.0        # seconds between samples
MIN_VALID_SAMPLES = 5        # fewer valid samples than this -> "not reliable"
MAX_STD_DEG = 8.0            # larger spread than this -> "unstable, hold still"
WINDOW = "Joint Angle Calculation"

JOINTS = {
    "Left Elbow": (
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_ELBOW,
        mp_pose.PoseLandmark.LEFT_WRIST,
    ),
    "Right Elbow": (
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_ELBOW,
        mp_pose.PoseLandmark.RIGHT_WRIST,
    ),
    "Left Knee": (
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.LEFT_KNEE,
        mp_pose.PoseLandmark.LEFT_ANKLE,
    ),
    "Right Knee": (
        mp_pose.PoseLandmark.RIGHT_HIP,
        mp_pose.PoseLandmark.RIGHT_KNEE,
        mp_pose.PoseLandmark.RIGHT_ANKLE,
    ),
}


def calculate_angle(point_a, point_b, point_c):
    """Angle at point_b (degrees) between segments B->A and B->C (2D points)."""
    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    c = np.array(point_c, dtype=float)

    v1 = a - b
    v2 = c - b
    m1 = np.linalg.norm(v1)
    m2 = np.linalg.norm(v2)
    if m1 == 0 or m2 == 0:
        return None

    cosine = np.clip(np.dot(v1, v2) / (m1 * m2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def measure_joints(landmarks, frame_w, frame_h):
    """Measure every joint on one frame.

    Returns {joint_name: (avg_visibility, angle_2d or None)}.
    The angle is None when any of the 3 landmarks is below the threshold.
    """
    out = {}
    for name, (pa, pb, pc) in JOINTS.items():
        a, b, c = landmarks[pa.value], landmarks[pb.value], landmarks[pc.value]

        avg_vis = float(np.mean([a.visibility, b.visibility, c.visibility]))
        visible = min(a.visibility, b.visibility, c.visibility) >= VISIBILITY_THRESHOLD

        angle = None
        if visible:
            # Landmarks are normalised separately by width and height.
            # They MUST be scaled to pixels first, otherwise angles are distorted.
            angle = calculate_angle(
                [a.x * frame_w, a.y * frame_h],
                [b.x * frame_w, b.y * frame_h],
                [c.x * frame_w, c.y * frame_h],
            )
        out[name] = (avg_vis, angle)
    return out


def summarise(samples):
    """samples: list of dicts returned by measure_joints()."""
    print("\n--- JOINT ANGLES (median of valid samples) ---")
    for name in JOINTS:
        angles = [s[name][1] for s in samples if s[name][1] is not None]
        if len(angles) < MIN_VALID_SAMPLES:
            print(f"{name}: Not reliable (valid frames {len(angles)}/{len(samples)})")
            continue
        flag = "  <-- UNSTABLE, hold still" if np.std(angles) > MAX_STD_DEG else ""
        print(
            f"{name}: {np.median(angles):6.1f} deg "
            f"(std {np.std(angles):4.1f}) | "
            f"valid {len(angles)}/{len(samples)}{flag}"
        )

    print("\n--- LANDMARK VISIBILITY CHECK ---")
    for name in JOINTS:
        vis = [s[name][0] for s in samples]
        print(f"{name}: average visibility {np.mean(vis):.3f}")
    print("\nCapture completed.\n")


def put_text(frame, text, y=40, color=(0, 255, 0)):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def main():
    cap = cv2.VideoCapture(0)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    state = "IDLE"            # IDLE -> COUNTDOWN -> CAPTURE -> IDLE
    countdown_end = 0.0
    next_sample_time = 0.0
    samples = []

    print("Press SPACE to start. Press Q or ESC to exit.")

    with mp_pose.Pose(
        model_complexity=2,           # most accurate model (slower, fine for capture)
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                print("Camera frame not received.")
                break

            frame_h, frame_w = frame.shape[:2]

            # Process the ORIGINAL (un-mirrored) frame so Left/Right labels are
            # the person's real left and right.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)

            have_pose = results.pose_landmarks is not None
            if have_pose:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )

            now = time.monotonic()
            message, color = "Press SPACE to capture", (0, 255, 0)

            if state == "COUNTDOWN":
                remaining = countdown_end - now
                if remaining > 0:
                    message = f"Get into position: {int(remaining) + 1}"
                    color = (0, 255, 255)
                else:
                    state, samples, next_sample_time = "CAPTURE", [], now
                    print("Capturing...")

            if state == "CAPTURE":
                message = f"Hold still. Collecting: {len(samples)}/{NUM_SAMPLES}"
                if not have_pose:
                    message, color = "Pose lost - step back so your body is visible", (0, 0, 255)
                elif now >= next_sample_time:
                    samples.append(
                        measure_joints(results.pose_landmarks.landmark, frame_w, frame_h)
                    )
                    # schedule from NOW, never "+= 1", so samples stay 1 s apart
                    next_sample_time = now + SAMPLE_INTERVAL
                    print(f"Frame collected: {len(samples)}/{NUM_SAMPLES}")
                    if len(samples) == NUM_SAMPLES:
                        summarise(samples)
                        state = "IDLE"

            # Mirror only for display, then draw text (so text is not reversed)
            display = cv2.flip(frame, 1)
            put_text(display, message, color=color)
            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF
            if key == 32 and state == "IDLE":
                state = "COUNTDOWN"
                countdown_end = time.monotonic() + COUNTDOWN_SECONDS
                print(f"\nGet into position - capture starts in {COUNTDOWN_SECONDS} s...")
            elif key in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()