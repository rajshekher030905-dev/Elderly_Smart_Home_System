import cv2
import mediapipe as mp
import pandas as pd
import joblib
import math
import time
import serial
import threading
import re


# =========================================================
# SETTINGS
# =========================================================

SERIAL_PORT = "COM4"
BAUD_RATE = 115200


# =========================================================
# SHARED MPU6050 DATA
# =========================================================

total_acceleration = 0.0
fall_like_event = False

serial_running = True
serial_lock = threading.Lock()


# =========================================================
# ESP32 SERIAL READER
# =========================================================

def read_esp32():

    global total_acceleration
    global fall_like_event
    global serial_running

    try:

        esp32 = serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=1
        )

        print()
        print("========================================")
        print("       ESP32 CONNECTED")
        print("========================================")
        print("Port:", SERIAL_PORT)
        print()

        # ESP32 may reset when serial connection opens
        time.sleep(2)

        while serial_running:

            line = esp32.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not line:
                continue

            # -----------------------------------------
            # Read Total Acceleration
            # -----------------------------------------

            if "Total Acceleration:" in line:

                match = re.search(
                    r"Total Acceleration:\s*([-+]?\d*\.?\d+)",
                    line
                )

                if match:

                    acceleration = float(
                        match.group(1)
                    )

                    with serial_lock:
                        total_acceleration = acceleration


            # -----------------------------------------
            # Detect fall-like event
            # -----------------------------------------

            if "POSSIBLE FALL-LIKE EVENT" in line:

                with serial_lock:
                    fall_like_event = True


            # -----------------------------------------
            # Normal status
            # -----------------------------------------

            if "Status: NORMAL" in line:

                with serial_lock:
                    fall_like_event = False

        esp32.close()

    except serial.SerialException as error:

        print()
        print("ERROR: Could not connect to ESP32.")
        print(error)
        print()
        print("Check that:")
        print("1. ESP32 is connected")
        print("2. Port is COM4")
        print("3. Arduino Serial Monitor is CLOSED")


# =========================================================
# START ESP32 THREAD
# =========================================================

serial_thread = threading.Thread(
    target=read_esp32,
    daemon=True
)

serial_thread.start()


# =========================================================
# LOAD TRAINED ML MODEL
# =========================================================

print("Loading AI model...")

model = joblib.load(
    "activity_model.pkl"
)

print("AI model loaded successfully!")


# =========================================================
# MEDIAPIPE SETUP
# =========================================================

BaseOptions = mp.tasks.BaseOptions

PoseLandmarker = (
    mp.tasks.vision.PoseLandmarker
)

PoseLandmarkerOptions = (
    mp.tasks.vision.PoseLandmarkerOptions
)

RunningMode = (
    mp.tasks.vision.RunningMode
)


model_path = (
    "models/pose_landmarker_full.task"
)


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


landmarker = (
    PoseLandmarker.create_from_options(
        options
    )
)


# =========================================================
# CAMERA
# =========================================================

camera = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)


if not camera.isOpened():

    print("Camera could not be opened!")

    serial_running = False

    exit()


print()
print("========================================")
print("   ELDERLY SAFE SMART HOME")
print("   CAMERA + MPU6050 SYSTEM")
print("========================================")
print("Press Q to quit.")
print()


# =========================================================
# ANGLE CALCULATION
# =========================================================

def calculate_angle(a, b, c):

    angle = math.degrees(

        math.atan2(
            c[1] - b[1],
            c[0] - b[0]
        )

        -

        math.atan2(
            a[1] - b[1],
            a[0] - b[0]
        )
    )

    angle = abs(angle)

    if angle > 180:

        angle = 360 - angle

    return angle


# =========================================================
# FEATURE NAMES
# =========================================================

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


# =========================================================
# TIMESTAMP
# =========================================================

start_time = time.time()

last_timestamp = 0


# =========================================================
# MAIN LOOP
# =========================================================

try:

    while True:

        ret, frame = camera.read()

        if not ret:

            print("Failed to read camera!")

            break


        # ---------------------------------------------
        # Mirror camera
        # ---------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )


        # ---------------------------------------------
        # BGR → RGB
        # ---------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # ---------------------------------------------
        # MediaPipe image
        # ---------------------------------------------

        mp_image = mp.Image(

            image_format=(
                mp.ImageFormat.SRGB
            ),

            data=rgb_frame
        )


        # ---------------------------------------------
        # Timestamp
        # ---------------------------------------------

        timestamp_ms = int(

            (time.time() - start_time)
            * 1000
        )


        if timestamp_ms <= last_timestamp:

            timestamp_ms = (
                last_timestamp + 1
            )


        last_timestamp = timestamp_ms


        # ---------------------------------------------
        # Pose detection
        # ---------------------------------------------

        result = (
            landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )
        )


        # ---------------------------------------------
        # Get current MPU data
        # ---------------------------------------------

        with serial_lock:

            current_acceleration = (
                total_acceleration
            )

            current_fall_event = (
                fall_like_event
            )


        # =================================================
        # PERSON DETECTED
        # =================================================

        if result.pose_landmarks:

            landmarks = (
                result.pose_landmarks[0]
            )

            height, width, _ = (
                frame.shape
            )


            # ---------------------------------------------
            # Draw pose landmarks
            # ---------------------------------------------

            for landmark in landmarks:

                x = int(
                    landmark.x * width
                )

                y = int(
                    landmark.y * height
                )

                if (
                    0 <= x < width
                    and
                    0 <= y < height
                ):

                    cv2.circle(

                        frame,

                        (x, y),

                        4,

                        (0, 255, 0),

                        -1
                    )


            # ---------------------------------------------
            # Get required landmarks
            # ---------------------------------------------

            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]

            left_hip = landmarks[23]
            right_hip = landmarks[24]

            left_knee = landmarks[25]
            right_knee = landmarks[26]

            left_ankle = landmarks[27]
            right_ankle = landmarks[28]


            # ---------------------------------------------
            # Knee angles
            # ---------------------------------------------

            left_angle = calculate_angle(

                (
                    left_hip.x,
                    left_hip.y
                ),

                (
                    left_knee.x,
                    left_knee.y
                ),

                (
                    left_ankle.x,
                    left_ankle.y
                )
            )


            right_angle = calculate_angle(

                (
                    right_hip.x,
                    right_hip.y
                ),

                (
                    right_knee.x,
                    right_knee.y
                ),

                (
                    right_ankle.x,
                    right_ankle.y
                )
            )


            # ---------------------------------------------
            # SAME 14 FEATURES AS TRAINING
            # ---------------------------------------------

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


            # ---------------------------------------------
            # DataFrame
            # ---------------------------------------------

            input_data = pd.DataFrame(

                [features],

                columns=feature_names
            )


            # ---------------------------------------------
            # AI prediction
            # ---------------------------------------------

            prediction = (
                model.predict(
                    input_data
                )
            )

            activity = prediction[0]


            # ---------------------------------------------
            # Display activity
            # ---------------------------------------------

            cv2.putText(

                frame,

                "AI Activity: "
                + activity,

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 255, 0),

                2
            )


        else:

            activity = "UNKNOWN"

            cv2.putText(

                frame,

                "NO PERSON DETECTED",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 0, 255),

                2
            )


        # =================================================
        # MPU6050 DISPLAY
        # =================================================

        cv2.putText(

            frame,

            "MPU6050 Acc: "
            + f"{current_acceleration:.2f} g",

            (20, 75),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2
        )


        # =================================================
        # DECISION LOGIC
        # =================================================

        if current_fall_event:

            cv2.putText(

                frame,

                "!!! POSSIBLE FALL-LIKE EVENT !!!",

                (20, 115),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.75,

                (0, 0, 255),

                3
            )


            cv2.putText(

                frame,

                "CHECK PERSON IMMEDIATELY",

                (20, 150),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 0, 255),

                2
            )


        else:

            cv2.putText(

                frame,

                "Status: NORMAL",

                (20, 115),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 0),

                2
            )


        # =================================================
        # SYSTEM TITLE
        # =================================================

        cv2.putText(

            frame,

            "Elderly Safe Smart Home",

            (20, frame.shape[0] - 20),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2
        )


        # =================================================
        # SHOW CAMERA
        # =================================================

        cv2.imshow(

            "Elderly Safe Smart Home - Combined AI",

            frame
        )


        # =================================================
        # QUIT
        # =================================================

        if (
            cv2.waitKey(1) & 0xFF
            == ord("q")
        ):

            break


finally:

    serial_running = False

    camera.release()

    landmarker.close()

    cv2.destroyAllWindows()

    print()
    print("Combined system closed.")