import cv2
import mediapipe as mp
import pandas as pd
import joblib
import math
import time


# ==========================================
# Load trained ML model
# ==========================================

print("Loading AI model...")

model = joblib.load("activity_model.pkl")

print("AI model loaded successfully!")


# ==========================================
# MediaPipe setup
# ==========================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

model_path = "models/pose_landmarker_full.task"

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1,

    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
    min_tracking_confidence=0.3
)

landmarker = PoseLandmarker.create_from_options(options)


# ==========================================
# Camera
# ==========================================

camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not camera.isOpened():

    print("Camera could not be opened!")
    exit()


print()
print("========================================")
print("       LIVE AI ACTIVITY DETECTION")
print("========================================")
print("Press Q to quit.")


# ==========================================
# Angle calculation
# ==========================================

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


# ==========================================
# Feature names
# ==========================================

feature_names = [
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
    "right_ankle_y"
]


# ==========================================
# Timestamp
# ==========================================

start_time = time.time()
last_timestamp = 0


# ==========================================
# Main loop
# ==========================================

while True:

    ret, frame = camera.read()

    if not ret:

        print("Failed to read camera!")
        break


    # Mirror camera
    frame = cv2.flip(frame, 1)


    # BGR → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # Monotonically increasing timestamp
    timestamp_ms = int(
        (time.time() - start_time) * 1000
    )

    if timestamp_ms <= last_timestamp:
        timestamp_ms = last_timestamp + 1

    last_timestamp = timestamp_ms


    # Pose detection
    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )


    # ==========================================
    # Person detected
    # ==========================================

    if result.pose_landmarks:

        landmarks = result.pose_landmarks[0]

        height, width, _ = frame.shape


        # ======================================
        # Draw landmarks
        # ======================================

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


        # ======================================
        # Get landmarks
        # ======================================

        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]

        left_hip = landmarks[23]
        right_hip = landmarks[24]

        left_knee = landmarks[25]
        right_knee = landmarks[26]

        left_ankle = landmarks[27]
        right_ankle = landmarks[28]


        # ======================================
        # Calculate knee angles
        # ======================================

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


        # ======================================
        # Create feature list
        # ======================================

        features = [
            left_angle,
            right_angle,

            left_hip.x,
            left_hip.y,

            right_hip.x,
            right_hip.y,

            left_shoulder.x,
            left_shoulder.y,

            right_shoulder.x,
            right_shoulder.y,

            left_ankle.x,
            left_ankle.y,

            right_ankle.x,
            right_ankle.y
        ]


        # ======================================
        # Convert to DataFrame
        # ======================================

        input_data = pd.DataFrame(
            [features],
            columns=feature_names
        )


        # ======================================
        # AI prediction
        # ======================================

        prediction = model.predict(input_data)

        activity = prediction[0]


        # ======================================
        # Display prediction
        # ======================================

        cv2.putText(
            frame,
            "AI Prediction: " + activity,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )


        cv2.putText(
            frame,
            "Random Forest",
            (20, 80),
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
            0.9,
            (0, 0, 255),
            2
        )


    # ==========================================
    # Show camera
    # ==========================================

    cv2.imshow(
        "Elderly Safe Smart Home - AI Activity",
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ==========================================
# Cleanup
# ==========================================

camera.release()

landmarker.close()

cv2.destroyAllWindows()

print("Live AI detection closed.")