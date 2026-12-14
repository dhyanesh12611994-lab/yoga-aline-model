
import cv2
import mediapipe as mp
import numpy as np
import time

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Camera setup
cap = cv2.VideoCapture(0)

# Fullscreen camera window
cv2.namedWindow("Joint Angle Calculation", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "Joint Angle Calculation",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# Landmark visibility threshold
VISIBILITY_THRESHOLD = 0.6

# Define four joint angles
JOINTS = {
    "Left Elbow": (
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_ELBOW,
        mp_pose.PoseLandmark.LEFT_WRIST
    ),
    "Right Elbow": (
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_ELBOW,
        mp_pose.PoseLandmark.RIGHT_WRIST
    ),
    "Left Knee": (
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.LEFT_KNEE,
        mp_pose.PoseLandmark.LEFT_ANKLE
    ),
    "Right Knee": (
        mp_pose.PoseLandmark.RIGHT_HIP,
        mp_pose.PoseLandmark.RIGHT_KNEE,
        mp_pose.PoseLandmark.RIGHT_ANKLE
    )
}


# Calculate angle using 3D coordinates
def calculate_angle(point_a, point_b, point_c):

    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    c = np.array(point_c, dtype=float)

    vector_1 = a - b
    vector_2 = c - b

    magnitude_1 = np.linalg.norm(vector_1)
    magnitude_2 = np.linalg.norm(vector_2)

    if magnitude_1 == 0 or magnitude_2 == 0:
        return None

    dot_product = np.dot(vector_1, vector_2)

    cosine_angle = dot_product / (magnitude_1 * magnitude_2)

    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine_angle))

    return angle


# Store angle and visibility measurements
angle_samples = {name: [] for name in JOINTS}
visibility_samples = {name: [] for name in JOINTS}

capture_active = False
sample_count = 0
next_sample_time = 0

print("Press SPACE to start 10-second capture.")
print("Press Q or ESC to exit.")


with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Camera frame not received.")
            break

        # Mirror camera image
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = pose.process(rgb_frame)

        if results.pose_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            current_time = time.monotonic()

            # Collect one sample every second
            if capture_active and current_time >= next_sample_time:

                image_landmarks = results.pose_landmarks.landmark

                if results.pose_world_landmarks:

                    world_landmarks = (
                        results.pose_world_landmarks.landmark
                    )

                    # Process all four joints
                    for joint_name, points in JOINTS.items():

                        point_a, point_b, point_c = points

                        # Image landmarks for visibility
                        image_a = image_landmarks[point_a.value]
                        image_b = image_landmarks[point_b.value]
                        image_c = image_landmarks[point_c.value]

                        # World landmarks for 3D coordinates
                        landmark_a = world_landmarks[point_a.value]
                        landmark_b = world_landmarks[point_b.value]
                        landmark_c = world_landmarks[point_c.value]

                        # Calculate average visibility
                        average_visibility = np.mean([
                            image_a.visibility,
                            image_b.visibility,
                            image_c.visibility
                        ])

                        visibility_samples[joint_name].append(
                            average_visibility
                        )

                        # Check visibility threshold
                        if (
                            image_a.visibility >= VISIBILITY_THRESHOLD
                            and image_b.visibility >= VISIBILITY_THRESHOLD
                            and image_c.visibility >= VISIBILITY_THRESHOLD
                        ):

                            angle = calculate_angle(
                                [
                                    landmark_a.x,
                                    landmark_a.y,
                                    landmark_a.z
                                ],
                                [
                                    landmark_b.x,
                                    landmark_b.y,
                                    landmark_b.z
                                ],
                                [
                                    landmark_c.x,
                                    landmark_c.y,
                                    landmark_c.z
                                ]
                            )

                            if angle is not None:
                                angle_samples[joint_name].append(angle)

                # Count one captured frame
                sample_count += 1

                print(f"Frame collected: {sample_count}/10")

                next_sample_time += 1

                # Finish after 10 samples
                if sample_count == 10:

                    capture_active = False

                    print("\n--- FINAL 3D JOINT ANGLES ---")

                    for joint_name, values in angle_samples.items():

                        if values:

                            average_angle = np.mean(values)

                            print(
                                f"{joint_name}: "
                                f"{average_angle:.2f} degrees "
                                f"(Valid frames: {len(values)}/10)"
                            )

                        else:

                            print(
                                f"{joint_name}: Not reliable "
                                "(No valid frames)"
                            )

                    # Print visibility measurements
                    print("\n--- LANDMARK VISIBILITY CHECK ---")

                    for joint_name, values in visibility_samples.items():

                        if values:

                            average_visibility = np.mean(values)

                            print(
                                f"{joint_name}: "
                                f"Average visibility: "
                                f"{average_visibility:.3f}"
                            )

                        else:

                            print(
                                f"{joint_name}: No visibility data"
                            )

                    print("\nCapture completed.")

        # Display instructions
        if not capture_active:

            cv2.putText(
                frame,
                "Press SPACE to capture",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame,
                f"Collecting: {sample_count}/10",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow("Joint Angle Calculation", frame)

        key = cv2.waitKey(1) & 0xFF

        # Start or restart capture
        if key == 32 and not capture_active:

            angle_samples = {name: [] for name in JOINTS}
            visibility_samples = {name: [] for name in JOINTS}

            sample_count = 0
            capture_active = True

            next_sample_time = time.monotonic() + 1

            print("\nStarting 10-second capture...")

        elif key == ord('q') or key == 27:
            break


cap.release()
cv2.destroyAllWindows()

