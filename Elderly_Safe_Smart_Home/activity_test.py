import cv2
import mediapipe as mp
import math
import time

# --------------------------------
# MediaPipe setup
# --------------------------------

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

model_path = "models/pose_landmarker_full.task"

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.VIDEO,
    num_poses=1,

    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
    min_tracking_confidence=0.3
)

landmarker = PoseLandmarker.create_from_options(options)

# --------------------------------
# Camera
# --------------------------------

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera could not be opened!")
    exit()

print("Camera + Activity Detection started!")
print("Press Q to close.")

# --------------------------------
# Function to calculate angle
# --------------------------------

def calculate_angle(a, b, c):

    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0])
        -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


# --------------------------------
# Main loop
# --------------------------------

while True:

    ret, frame = camera.read()

    if not ret:
        print("Failed to read camera!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(time.time() * 1000)

    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )

    # --------------------------------
    # Pose detected
    # --------------------------------

    if result.pose_landmarks:

        landmarks = result.pose_landmarks[0]

        height, width, _ = frame.shape

        # Draw landmarks
        for landmark in landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            if 0 <= x < width and 0 <= y < height:

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

        # --------------------------------
        # Important landmarks
        # --------------------------------

        left_hip = landmarks[23]
        left_knee = landmarks[25]
        left_ankle = landmarks[27]

        right_hip = landmarks[24]
        right_knee = landmarks[26]
        right_ankle = landmarks[28]

        # Coordinates
        left_hip_point = (
            left_hip.x,
            left_hip.y
        )

        left_knee_point = (
            left_knee.x,
            left_knee.y
        )

        left_ankle_point = (
            left_ankle.x,
            left_ankle.y
        )

        right_hip_point = (
            right_hip.x,
            right_hip.y
        )

        right_knee_point = (
            right_knee.x,
            right_knee.y
        )

        right_ankle_point = (
            right_ankle.x,
            right_ankle.y
        )

        # --------------------------------
        # Calculate knee angles
        # --------------------------------

        left_angle = calculate_angle(
            left_hip_point,
            left_knee_point,
            left_ankle_point
        )

        right_angle = calculate_angle(
            right_hip_point,
            right_knee_point,
            right_ankle_point
        )

        average_angle = (
            left_angle + right_angle
        ) / 2

        # --------------------------------
        # Basic activity classification
        # --------------------------------

        if average_angle > 150:

            activity = "STANDING"

        elif average_angle < 130:

            activity = "SITTING"

        else:

            activity = "MOVING / TRANSITION"

        # --------------------------------
        # Display activity
        # --------------------------------

        cv2.putText(
            frame,
            "Activity: " + activity,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Knee Angle: {average_angle:.1f}",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    else:

        cv2.putText(
            frame,
            "NO PERSON DETECTED",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # --------------------------------
    # Show camera
    # --------------------------------

    cv2.imshow(
        "Elderly Safe Smart Home - Activity Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
landmarker.close()
cv2.destroyAllWindows()

print("Activity detection closed.")