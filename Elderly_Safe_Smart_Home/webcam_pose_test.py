import cv2
import mediapipe as mp
import os
import time

# Model path
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "pose_landmarker_full.task"
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Pose model not found: {MODEL_PATH}")

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open your external LAPCARE webcam
camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError("Could not open a webcam.")

print("Pose detection started. Press Q to quit.")

connections = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

with PoseLandmarker.create_from_options(options) as landmarker:
    start_time = time.monotonic()
    previous_timestamp = -1

    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.monotonic() - start_time) * 1000)
        timestamp = max(timestamp, previous_timestamp + 1)
        previous_timestamp = timestamp

        result = landmarker.detect_for_video(mp_image, timestamp)

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            height, width = frame.shape[:2]

            # Draw detected landmarks
            for landmark in landmarks:
                x = int(landmark.x * width)
                y = int(landmark.y * height)

                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            # Draw body connections
            for connection in connections:
                start = landmarks[connection.start]
                end = landmarks[connection.end]

                x1, y1 = int(start.x * width), int(start.y * height)
                x2, y2 = int(end.x * width), int(end.y * height)

                if (
                    0 <= x1 < width and 0 <= y1 < height
                    and 0 <= x2 < width and 0 <= y2 < height
                ):
                    cv2.line(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 2
                    )

            label = "PERSON DETECTED"
            color = (0, 255, 0)
        else:
            label = "NO PERSON DETECTED"
            color = (0, 0, 255)

        cv2.putText(
            frame, label, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
        )

        cv2.imshow("Elderly Safe Home - Pose Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()