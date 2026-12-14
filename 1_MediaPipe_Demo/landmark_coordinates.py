
# import cv2
# import mediapipe as mp

# # Initialize MediaPipe
# mp_pose = mp.solutions.pose
# mp_drawing = mp.solutions.drawing_utils

# # Open webcam
# cap = cv2.VideoCapture(0)

# with mp_pose.Pose(
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5
# ) as pose:

#     while cap.isOpened():

#         success, frame = cap.read()

#         if not success:
#             print("Camera not detected")
#             break

#         # Convert BGR to RGB
#         image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#         # Detect landmarks
#         results = pose.process(image)

#         # Convert back to BGR
#         image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

#         if results.pose_landmarks:

#             # Draw skeleton
#             mp_drawing.draw_landmarks(
#                 image,
#                 results.pose_landmarks,
#                 mp_pose.POSE_CONNECTIONS
#             )

#             # Extract landmark coordinates
#             landmarks = results.pose_landmarks.landmark

#             # Display selected landmarks
#             important_points = {
#                 "Left Shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
#                 "Right Shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
#                 "Left Elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
#                 "Right Elbow": mp_pose.PoseLandmark.RIGHT_ELBOW,
#                 "Left Hip": mp_pose.PoseLandmark.LEFT_HIP,
#                 "Right Hip": mp_pose.PoseLandmark.RIGHT_HIP,
#                 "Left Knee": mp_pose.PoseLandmark.LEFT_KNEE,
#                 "Right Knee": mp_pose.PoseLandmark.RIGHT_KNEE,
#                 "Left Ankle": mp_pose.PoseLandmark.LEFT_ANKLE,
#                 "Right Ankle": mp_pose.PoseLandmark.RIGHT_ANKLE
#             }

#             print("\n--- BODY LANDMARKS ---")

#             for name, point in important_points.items():

#                 landmark = landmarks[point.value]

#                 print(
#                     name,
#                     "X:", round(landmark.x, 3),
#                     "Y:", round(landmark.y, 3),
#                     "Z:", round(landmark.z, 3),
#                     "Visibility:", round(landmark.visibility, 3)
#                 )

        
#         # Show camera in fullscreen
#         cv2.namedWindow("Landmark Coordinates", cv2.WINDOW_NORMAL)

#         cv2.setWindowProperty(
#             "Landmark Coordinates",
#             cv2.WND_PROP_FULLSCREEN,
#             cv2.WINDOW_FULLSCREEN
#         )

#         cv2.imshow("Landmark Coordinates", image)

#         if cv2.waitKey(5) & 0xFF == 27:
#             break

# cap.release()
# cv2.destroyAllWindows()


# import cv2
# import mediapipe as mp

# # Initialize MediaPipe
# mp_pose = mp.solutions.pose
# mp_drawing = mp.solutions.drawing_utils

# # Open webcam
# cap = cv2.VideoCapture(0)

# # Fullscreen window
# window_name = "Smart Posture Monitoring"
# cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
# cv2.setWindowProperty(
#     window_name,
#     cv2.WND_PROP_FULLSCREEN,
#     cv2.WINDOW_FULLSCREEN
# )

# # Capture button state
# capture_requested = False
# button_rect = (0, 0, 0, 0)


# # Function to detect mouse clicks
# def mouse_callback(event, x, y, flags, param):
#     global capture_requested

#     if event == cv2.EVENT_LBUTTONDOWN:
#         x1, y1, x2, y2 = button_rect

#         if x1 <= x <= x2 and y1 <= y <= y2:
#             capture_requested = True


# cv2.setMouseCallback(window_name, mouse_callback)


# with mp_pose.Pose(
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5
# ) as pose:

#     captured = False
#     captured_image = None

#     while cap.isOpened():

#         # LIVE PREVIEW MODE
#         if not captured:

#             success, frame = cap.read()

#             if not success:
#                 print("Camera not detected")
#                 break

#             height, width = frame.shape[:2]

#             # Keep a clean copy before drawing the button
#             original_frame = frame.copy()

#             # Draw capture button
#             button_width = 220
#             button_height = 60

#             x1 = width - button_width - 30
#             y1 = height - button_height - 30
#             x2 = width - 30
#             y2 = height - 30

#             button_rect = (x1, y1, x2, y2)

#             cv2.rectangle(
#                 frame, (x1, y1), (x2, y2),
#                 (0, 180, 0), -1
#             )

#             cv2.putText(
#                 frame, "CAPTURE",
#                 (x1 + 35, y1 + 40),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 1, (255, 255, 255), 2
#             )

#             cv2.putText(
#                 frame, "Position yourself and capture",
#                 (30, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.8, (255, 255, 255), 2
#             )

#             cv2.imshow(window_name, frame)

#             key = cv2.waitKey(1) & 0xFF

#             # SPACE also captures
#             if key == 32 or capture_requested:

#                 capture_requested = False

#                 # Save the clean camera frame without button graphics
#                 captured_image = original_frame.copy()

#                 # Process only this captured frame
#                 rgb_image = cv2.cvtColor(
#                     captured_image,
#                     cv2.COLOR_BGR2RGB
#                 )

#                 results = pose.process(rgb_image)

#                 if results.pose_landmarks:

#                     mp_drawing.draw_landmarks(
#                         captured_image,
#                         results.pose_landmarks,
#                         mp_pose.POSE_CONNECTIONS
#                     )

#                     landmarks = results.pose_landmarks.landmark

#                     important_points = {
#                         "Left Shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
#                         "Right Shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
#                         "Left Elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
#                         "Right Elbow": mp_pose.PoseLandmark.RIGHT_ELBOW,
#                         "Left Hip": mp_pose.PoseLandmark.LEFT_HIP,
#                         "Right Hip": mp_pose.PoseLandmark.RIGHT_HIP,
#                         "Left Knee": mp_pose.PoseLandmark.LEFT_KNEE,
#                         "Right Knee": mp_pose.PoseLandmark.RIGHT_KNEE,
#                         "Left Ankle": mp_pose.PoseLandmark.LEFT_ANKLE,
#                         "Right Ankle": mp_pose.PoseLandmark.RIGHT_ANKLE
#                     }

#                     print("\n--- CAPTURED BODY LANDMARKS ---")

#                     for name, point in important_points.items():

#                         landmark = landmarks[point.value]

#                         print(
#                             name,
#                             "X:", round(landmark.x, 3),
#                             "Y:", round(landmark.y, 3),
#                             "Z:", round(landmark.z, 3),
#                             "Visibility:", round(landmark.visibility, 3)
#                         )

#                     print("\nCapture completed!")

#                 else:
#                     print("No body detected. Please retake the image.")

#                 # Save captured image
#                 cv2.imwrite(
#                     "captured_posture.jpg",
#                     captured_image
#                 )

#                 captured = True

#             elif key == 27:
#                 break

#         # CAPTURED IMAGE MODE
#         else:

#             cv2.imshow(window_name, captured_image)

#             key = cv2.waitKey(0) & 0xFF

#             if key == ord('r') or key == ord('R'):
#                 captured = False
#                 print("\nReady for another capture.")

#             elif key == 27 or key == ord('q'):
#                 break


# cap.release()
# cv2.destroyAllWindows()


import cv2
import mediapipe as mp
import time

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

# Fullscreen window
window_name = "Smart Posture Monitoring"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# Capture button settings
capture_requested = False
button_rect = (0, 0, 0, 0)


# Detect mouse clicks
def mouse_callback(event, x, y, flags, param):
    global capture_requested

    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1, x2, y2 = button_rect

        if x1 <= x <= x2 and y1 <= y <= y2:
            capture_requested = True


cv2.setMouseCallback(window_name, mouse_callback)


# Important body landmarks
important_points = {
    "Left Shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
    "Right Shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
    "Left Elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
    "Right Elbow": mp_pose.PoseLandmark.RIGHT_ELBOW,
    "Left Hip": mp_pose.PoseLandmark.LEFT_HIP,
    "Right Hip": mp_pose.PoseLandmark.RIGHT_HIP,
    "Left Knee": mp_pose.PoseLandmark.LEFT_KNEE,
    "Right Knee": mp_pose.PoseLandmark.RIGHT_KNEE,
    "Left Ankle": mp_pose.PoseLandmark.LEFT_ANKLE,
    "Right Ankle": mp_pose.PoseLandmark.RIGHT_ANKLE
}

# Capture settings
TOTAL_FRAMES = 10
INTERVAL = 1.0
VISIBILITY_THRESHOLD = 0.6

# Store valid observations for each landmark
observations = {name: [] for name in important_points}

capturing = False
completed = False

sample_count = 0
next_sample_time = 0

final_image = None


with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while cap.isOpened():

        # Read webcam
        success, frame = cap.read()

        if not success:
            print("Camera not detected")
            break

        original_frame = frame.copy()
        display_frame = frame.copy()

        height, width = frame.shape[:2]

        key = cv2.waitKey(1) & 0xFF

        # START CAPTURE
        if not capturing and not completed:

            button_width = 220
            button_height = 60

            x1 = width - button_width - 30
            y1 = height - button_height - 30
            x2 = width - 30
            y2 = height - 30

            button_rect = (x1, y1, x2, y2)

            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 180, 0),
                -1
            )

            cv2.putText(
                display_frame,
                "CAPTURE",
                (x1 + 35, y1 + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                "Position yourself and hold your pose",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            if key == 32 or capture_requested:

                capture_requested = False

                observations = {
                    name: [] for name in important_points
                }

                sample_count = 0
                capturing = True

                # First frame will be collected after 1 second
                next_sample_time = time.monotonic() + INTERVAL

                print("\nCapture started. Hold your posture!")

        # CAPTURE 10 FRAMES
        elif capturing:

            current_time = time.monotonic()

            if current_time >= next_sample_time:

                rgb_image = cv2.cvtColor(
                    original_frame,
                    cv2.COLOR_BGR2RGB
                )

                results = pose.process(rgb_image)

                sample_count += 1

                if results.pose_landmarks:

                    landmarks = results.pose_landmarks.landmark

                    for name, point in important_points.items():

                        landmark = landmarks[point.value]

                        # Accept only reliable and in-frame landmarks
                        if (
                            landmark.visibility >= VISIBILITY_THRESHOLD
                            and 0 <= landmark.x <= 1
                            and 0 <= landmark.y <= 1
                        ):

                            observations[name].append([
                                landmark.x,
                                landmark.y,
                                landmark.z,
                                landmark.visibility
                            ])

                    # Keep the latest detected skeleton image
                    final_image = original_frame.copy()

                    mp_drawing.draw_landmarks(
                        final_image,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS
                    )

                # Schedule next frame
                next_sample_time += INTERVAL

                print(
                    "Frame collected:",
                    sample_count,
                    "/",
                    TOTAL_FRAMES
                )

                # FINISH AFTER 10 FRAMES
                if sample_count == TOTAL_FRAMES:

                    capturing = False
                    completed = True

                    print("\n--- FINAL BODY LANDMARKS ---")

                    for name, values in observations.items():

                        if values:

                            average = [
                                sum(row[i] for row in values) / len(values)
                                for i in range(4)
                            ]

                            print(
                                name,
                                "X:", round(average[0], 3),
                                "Y:", round(average[1], 3),
                                "Z:", round(average[2], 3),
                                "Visibility:", round(average[3], 3),
                                "Valid frames:", len(values)
                            )

                        else:
                            print(
                                name,
                                "Not reliable - insufficient valid frames"
                            )

                    print("\nCapture completed!")

                    if final_image is not None:
                        cv2.imwrite(
                            "captured_posture.jpg",
                            final_image
                        )

            # Show capture progress
            cv2.putText(
                display_frame,
                f"CAPTURING: {sample_count}/{TOTAL_FRAMES}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                "Please hold your posture",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

        # SHOW FINAL RESULT
        elif completed:

            if final_image is not None:
                display_frame = final_image.copy()

            cv2.putText(
                display_frame,
                "CAPTURE COMPLETE - Press R to retake",
                (30, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        # Display camera
        cv2.imshow(window_name, display_frame)

        # RETAKE
        if completed and (key == ord('r') or key == ord('R')):

            completed = False
            final_image = None

            print("\nReady for another capture.")

        # EXIT
        if key == 27 or key == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()
