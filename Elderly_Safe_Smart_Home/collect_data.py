import cv2
import mediapipe as mp
import math
import time
import csv
import os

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

print()
print("========================================")
print("     ACTIVITY DATA COLLECTION")
print("========================================")
print()
print("S = Start STANDING collection")
print("D = Start SITTING collection")
print("W = Start WALKING collection")
print("Q = Quit")
print()
print("Each activity will collect 100 samples.")
print()

# --------------------------------
# CSV file
# --------------------------------

csv_file = "activity_dataset.csv"

file_exists = os.path.exists(csv_file)

file = open(csv_file, "a", newline="")

writer = csv.writer(file)

if not file_exists:

    writer.writerow([
        "left_knee_angle",
        "right_knee_angle",
        "left_hip_x",
        "left_hip_y",
        "right_hip_x",
        "right_hip_y",
        "left_shoulder_x",
        "left_shoulder_y",
        "right_shoulder_x",
        "right_shoulder_y",
        "left_ankle_x",
        "left_ankle_y",
        "right_ankle_x",
        "right_ankle_y",
        "label"
    ])

# --------------------------------
# Angle function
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
# Collection variables
# --------------------------------

current_activity = None
sample_count = 0

last_sample_time = 0

sample_interval = 0.1


# --------------------------------
# Main loop
# --------------------------------

while True:

    ret, frame = camera.read()

    if not ret:
        print("Failed to read camera!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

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
    # Keyboard controls
    # --------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break

    elif key == ord("s"):

        current_activity = "STANDING"
        sample_count = 0

        print()
        print("Collecting STANDING data...")

    elif key == ord("d"):

        current_activity = "SITTING"
        sample_count = 0

        print()
        print("Collecting SITTING data...")

    elif key == ord("w"):

        current_activity = "WALKING"
        sample_count = 0

        print()
        print("Collecting WALKING data...")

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

        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]

        left_hip = landmarks[23]
        right_hip = landmarks[24]

        left_knee = landmarks[25]
        right_knee = landmarks[26]

        left_ankle = landmarks[27]
        right_ankle = landmarks[28]

        # --------------------------------
        # Calculate knee angles
        # --------------------------------

        left_angle = calculate_angle(
            (left_hip.x, left_hip.y),
            (left_knee.x, left_knee.y),
            (left_ankle.x, left_ankle.y)
        )

        right_angle = calculate_angle(
            (right_hip.x, right_hip.y),
            (right_knee.x, right_knee.y),
            (right_ankle.x, right_ankle.y)
        )

        # --------------------------------
        # Collect data
        # --------------------------------

        current_time = time.time()

        if (
            current_activity is not None
            and sample_count < 100
            and current_time - last_sample_time >= sample_interval
        ):

            writer.writerow([
                round(left_angle, 2),
                round(right_angle, 2),

                round(left_hip.x, 4),
                round(left_hip.y, 4),

                round(right_hip.x, 4),
                round(right_hip.y, 4),

                round(left_shoulder.x, 4),
                round(left_shoulder.y, 4),

                round(right_shoulder.x, 4),
                round(right_shoulder.y, 4),

                round(left_ankle.x, 4),
                round(left_ankle.y, 4),

                round(right_ankle.x, 4),
                round(right_ankle.y, 4),

                current_activity
            ])

            file.flush()

            sample_count += 1
            last_sample_time = current_time

        # --------------------------------
        # Display status
        # --------------------------------

        if current_activity is not None:

            cv2.putText(
                frame,
                f"Collecting: {current_activity}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {sample_count}/100",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            if sample_count >= 100:

                cv2.putText(
                    frame,
                    "COLLECTION COMPLETE",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                current_activity = None
                sample_count = 0

        else:

            cv2.putText(
                frame,
                "Press S=Standing D=Sitting W=Walking",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

    else:

        cv2.putText(
            frame,
            "NO PERSON DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

    # --------------------------------
    # Display camera
    # --------------------------------

    cv2.imshow(
        "Elderly Safe Smart Home - Data Collection",
        frame
    )


# --------------------------------
# Cleanup
# --------------------------------

file.close()
camera.release()
landmarker.close()
cv2.destroyAllWindows()

print()
print("Data collection stopped.")
print(f"Dataset saved as: {csv_file}")