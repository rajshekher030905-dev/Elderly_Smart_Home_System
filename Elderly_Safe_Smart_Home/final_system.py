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
# CONFIGURATION
# =========================================================

SERIAL_PORT = "COM4"
BAUD_RATE = 115200

MODEL_PATH = "models/pose_landmarker_full.task"
AI_MODEL = "activity_model.pkl"


# =========================================================
# GLOBAL ESP32 VARIABLES
# =========================================================

mpu_acceleration = 0.0
mpu_sudden_motion = False

serial_running = True
serial_lock = threading.Lock()


# =========================================================
# ESP32 SERIAL READER
# =========================================================

def read_esp32():

    global mpu_acceleration
    global mpu_sudden_motion
    global serial_running

    try:

        esp32 = serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=1
        )

        print()
        print("========================================")
        print("          ESP32 CONNECTED")
        print("========================================")
        print("Port:", SERIAL_PORT)
        print()

        time.sleep(2)

        while serial_running:

            line = esp32.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if not line:
                continue


            # ---------------------------------------------
            # READ TOTAL ACCELERATION
            # ---------------------------------------------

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

                        mpu_acceleration = acceleration


            # ---------------------------------------------
            # MPU SUDDEN MOTION
            # ---------------------------------------------

            if "POSSIBLE FALL-LIKE EVENT" in line:

                with serial_lock:

                    mpu_sudden_motion = True


            # ---------------------------------------------
            # NORMAL
            # ---------------------------------------------

            if "Status: NORMAL" in line:

                with serial_lock:

                    mpu_sudden_motion = False


        esp32.close()


    except serial.SerialException as error:

        print()
        print("ERROR: Could not connect to ESP32.")
        print(error)
        print()
        print("Check:")
        print("1. ESP32 is connected")
        print("2. Port is COM4")
        print("3. Arduino Serial Monitor is CLOSED")
        print()


# =========================================================
# START ESP32 THREAD
# =========================================================

serial_thread = threading.Thread(
    target=read_esp32,
    daemon=True
)

serial_thread.start()


# =========================================================
# LOAD RANDOM FOREST MODEL
# =========================================================

print("Loading AI activity model...")

model = joblib.load(AI_MODEL)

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


options = PoseLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=RunningMode.VIDEO,

    num_poses=1,

    min_pose_detection_confidence=0.3,

    min_pose_presence_confidence=0.3,

    min_tracking_confidence=0.3
)


landmarker = PoseLandmarker.create_from_options(
    options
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
print("     ELDERLY SAFE SMART HOME")
print("        FINAL INTEGRATED SYSTEM")
print("========================================")
print()
print("Camera       : ACTIVE")
print("MediaPipe    : ACTIVE")
print("RandomForest : ACTIVE")
print("ESP32        : ACTIVE")
print("MPU6050      : ACTIVE")
print()
print("Press Q to quit.")
print()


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
# ANGLE FUNCTION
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
# FALL DETECTION VARIABLES
# =========================================================

start_time = time.time()

last_timestamp = 0


baseline_height = None
baseline_width = None

previous_center_y = None
previous_time = None


calibration_start = time.time()


camera_fall_candidate = None

camera_fall_detected = False

camera_fall_alert_start = None


# =========================================================
# FALL DETECTION THRESHOLDS
# =========================================================

DOWNWARD_SPEED_THRESHOLD = 0.45

BODY_WIDTH_RATIO = 1.25

BODY_HEIGHT_RATIO = 0.75

TORSO_ANGLE_THRESHOLD = 45

CONFIRM_TIME = 0.30

ALERT_DURATION = 5.0


# =========================================================
# MAIN LOOP
# =========================================================

try:

    while True:


        # =================================================
        # READ CAMERA
        # =================================================

        ret, frame = camera.read()


        if not ret:

            print("Failed to read camera!")

            break


        frame = cv2.flip(
            frame,
            1
        )


        height, width, _ = frame.shape


        # =================================================
        # RGB
        # =================================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb_frame
        )


        # =================================================
        # TIMESTAMP
        # =================================================

        timestamp_ms = int(

            (time.time() - start_time)
            * 1000
        )


        if timestamp_ms <= last_timestamp:

            timestamp_ms = (
                last_timestamp + 1
            )


        last_timestamp = timestamp_ms


        # =================================================
        # MEDIAPIPE
        # =================================================

        result = landmarker.detect_for_video(

            mp_image,

            timestamp_ms
        )


        current_time = time.time()


        # =================================================
        # GET ESP32 VALUES
        # =================================================

        with serial_lock:

            current_mpu_acc = (
                mpu_acceleration
            )

            current_mpu_motion = (
                mpu_sudden_motion
            )


        # =================================================
        # PERSON DETECTED
        # =================================================

        if result.pose_landmarks:

            landmarks = (
                result.pose_landmarks[0]
            )


            # =================================================
            # BODY POINTS
            # =================================================

            points_x = []
            points_y = []


            for landmark in landmarks:

                if landmark.visibility < 0.4:

                    continue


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

                    points_x.append(x)

                    points_y.append(y)


                    cv2.circle(

                        frame,

                        (x, y),

                        4,

                        (0, 255, 0),

                        -1
                    )


            # =================================================
            # BODY BOUNDING BOX
            # =================================================

            if len(points_x) > 10:

                min_x = min(points_x)
                max_x = max(points_x)

                min_y = min(points_y)
                max_y = max(points_y)


                body_width = (
                    max_x - min_x
                )

                body_height = (
                    max_y - min_y
                )


                body_center_y = (
                    min_y + max_y
                ) / 2


                # Draw bounding box

                cv2.rectangle(

                    frame,

                    (min_x, min_y),

                    (max_x, max_y),

                    (255, 255, 0),

                    2
                )


                # =================================================
                # RANDOM FOREST ACTIVITY
                # =================================================

                left_shoulder = landmarks[11]
                right_shoulder = landmarks[12]

                left_hip = landmarks[23]
                right_hip = landmarks[24]

                left_knee = landmarks[25]
                right_knee = landmarks[26]

                left_ankle = landmarks[27]
                right_ankle = landmarks[28]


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


                input_data = pd.DataFrame(

                    [features],

                    columns=feature_names
                )


                prediction = model.predict(
                    input_data
                )


                activity = prediction[0]


                # =================================================
                # TORSO ANGLE
                # =================================================

                shoulder_x = (

                    left_shoulder.x
                    +
                    right_shoulder.x

                ) / 2


                shoulder_y = (

                    left_shoulder.y
                    +
                    right_shoulder.y

                ) / 2


                hip_x = (

                    left_hip.x
                    +
                    right_hip.x

                ) / 2


                hip_y = (

                    left_hip.y
                    +
                    right_hip.y

                ) / 2


                dx = (
                    hip_x - shoulder_x
                )

                dy = (
                    hip_y - shoulder_y
                )


                torso_angle = math.degrees(

                    math.atan2(
                        abs(dx),
                        abs(dy)
                    )
                )


                # =================================================
                # CALIBRATION
                # =================================================

                elapsed = (

                    current_time
                    -
                    calibration_start
                )


                if elapsed < 5:

                    if baseline_height is None:

                        baseline_height = (
                            body_height
                        )

                        baseline_width = (
                            body_width
                        )

                    else:

                        baseline_height = (

                            0.95
                            * baseline_height
                            +
                            0.05
                            * body_height
                        )

                        baseline_width = (

                            0.95
                            * baseline_width
                            +
                            0.05
                            * body_width
                        )


                    camera_fall_detected = False


                    cv2.putText(

                        frame,

                        "CALIBRATING...",

                        (20, 40),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.8,

                        (0, 255, 255),

                        2
                    )


                else:

                    # =================================================
                    # RATIOS
                    # =================================================

                    height_ratio = (

                        body_height
                        /
                        max(
                            baseline_height,
                            1
                        )
                    )


                    width_ratio = (

                        body_width
                        /
                        max(
                            baseline_width,
                            1
                        )
                    )


                    # =================================================
                    # DOWNWARD MOVEMENT
                    # =================================================

                    downward_speed = 0.0


                    if previous_center_y is not None:

                        dt = (

                            current_time
                            -
                            previous_time
                        )


                        if dt > 0:

                            downward_speed = (

                                body_center_y
                                -
                                previous_center_y
                            ) / dt


                    previous_center_y = (
                        body_center_y
                    )

                    previous_time = (
                        current_time
                    )


                    # =================================================
                    # FALL CONDITIONS
                    # =================================================

                    sudden_downward_motion = (

                        downward_speed
                        >
                        DOWNWARD_SPEED_THRESHOLD
                    )


                    body_became_wide = (

                        width_ratio
                        >
                        BODY_WIDTH_RATIO
                    )


                    body_became_short = (

                        height_ratio
                        <
                        BODY_HEIGHT_RATIO
                    )


                    horizontal_posture = (

                        torso_angle
                        >
                        TORSO_ANGLE_THRESHOLD
                    )


                    camera_fall_condition = (

                        (
                            sudden_downward_motion
                            and
                            horizontal_posture
                        )

                        or

                        (
                            body_became_wide
                            and
                            body_became_short
                            and
                            horizontal_posture
                        )
                    )


                    # =================================================
                    # CONFIRM CAMERA FALL
                    # =================================================

                    if camera_fall_condition:

                        if camera_fall_candidate is None:

                            camera_fall_candidate = (
                                current_time
                            )


                        elif (

                            current_time
                            -
                            camera_fall_candidate

                            >=

                            CONFIRM_TIME
                        ):

                            camera_fall_detected = True

                            camera_fall_alert_start = (
                                current_time
                            )


                    else:

                        if not camera_fall_detected:

                            camera_fall_candidate = None


                    # =================================================
                    # CAMERA ALERT TIMEOUT
                    # =================================================

                    if camera_fall_detected:

                        if (

                            current_time
                            -
                            camera_fall_alert_start

                            >

                            ALERT_DURATION
                        ):

                            camera_fall_detected = False

                            camera_fall_candidate = None


                # =================================================
                # DISPLAY ACTIVITY
                # =================================================

                cv2.putText(

                    frame,

                    "AI Activity: "
                    + str(activity),

                    (20, 40),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.75,

                    (0, 255, 0),

                    2
                )


                # =================================================
                # DISPLAY MPU6050
                # =================================================

                cv2.putText(

                    frame,

                    "MPU6050 Acc: "
                    + f"{current_mpu_acc:.2f} g",

                    (20, 75),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.65,

                    (255, 255, 255),

                    2
                )


                # =================================================
                # MPU STATUS
                # =================================================

                if current_mpu_motion:

                    cv2.putText(

                        frame,

                        "MPU: SUDDEN MOTION",

                        (20, 110),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.65,

                        (0, 165, 255),

                        2
                    )

                else:

                    cv2.putText(

                        frame,

                        "MPU: NORMAL",

                        (20, 110),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.65,

                        (0, 255, 0),

                        2
                    )


                # =================================================
                # FINAL FALL STATUS
                # =================================================

                if camera_fall_detected:

                    cv2.putText(

                        frame,

                        "!!! POSSIBLE FALL !!!",

                        (20, 155),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.9,

                        (0, 0, 255),

                        3
                    )


                    cv2.putText(

                        frame,

                        "CHECK PERSON IMMEDIATELY",

                        (20, 195),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.7,

                        (0, 0, 255),

                        2
                    )


                elif elapsed < 5:

                    pass


                else:

                    cv2.putText(

                        frame,

                        "System Status: NORMAL",

                        (20, 155),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.7,

                        (0, 255, 0),

                        2
                    )


        else:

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
        # PROJECT NAME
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
        # SHOW
        # =================================================

        cv2.imshow(

            "Elderly Safe Smart Home - FINAL SYSTEM",

            frame
        )


        # =================================================
        # QUIT
        # =================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


finally:

    serial_running = False

    camera.release()

    landmarker.close()

    cv2.destroyAllWindows()

    print()
    print("========================================")
    print("       FINAL SYSTEM CLOSED")
    print("========================================")