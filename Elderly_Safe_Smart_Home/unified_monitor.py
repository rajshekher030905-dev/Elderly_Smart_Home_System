import cv2
import mediapipe as mp
import serial
import threading
import time
import math
import os
import pandas as pd
import joblib
import csv
import re
import json
import urllib.request
import urllib.error
from datetime import datetime


# ==================================================
# CONFIGURATION
# =====================================================

SERIAL_PORT = "COM4"
BAUD_RATE = 115200

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

POSE_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "pose_landmarker_full.task"
)

ACTIVITY_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "activity_model.pkl"
)

if not os.path.exists(ACTIVITY_MODEL_PATH):
    ACTIVITY_MODEL_PATH = os.path.join(
        BASE_DIR, "activity_model.pkl"
    )

if not os.path.exists(POSE_MODEL_PATH):
    raise FileNotFoundError(
        f"Pose model not found: {POSE_MODEL_PATH}"
    )

if not os.path.exists(ACTIVITY_MODEL_PATH):
    raise FileNotFoundError(
        f"Activity model not found: {ACTIVITY_MODEL_PATH}"
    )


# Prototype warning thresholds.
# Adjust these values for your demonstration.
TEMP_HIGH = 35.0
TEMP_LOW = 10.0
HUMIDITY_HIGH = 80.0
HUMIDITY_LOW = 20.0

# These are configurable demonstration thresholds,
# not certified safety limits.


# =====================================================
# EVENT LOGGING
# =====================================================

LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

EVENT_FILE = os.path.join(LOG_DIR, "events.csv")

log_lock = threading.Lock()


def log_event(event_type, details=""):

    with log_lock:

        file_exists = os.path.exists(EVENT_FILE)

        try:
            with open(
                EVENT_FILE,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                if not file_exists or os.path.getsize(EVENT_FILE) == 0:
                    writer.writerow([
                        "timestamp",
                        "event",
                        "details"
                    ])

                writer.writerow([
                    datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    event_type,
                    details
                ])

            print(f"[EVENT] {event_type}: {details}")

        except OSError as error:
            print("Event logging error:", error)


# =====================================================
# LOAD RANDOM FOREST MODEL
# =====================================================

print("Loading Random Forest model...")

activity_model = joblib.load(ACTIVITY_MODEL_PATH)

print("Activity model loaded successfully!")

FEATURE_NAMES = [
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


# =====================================================
# MEDIAPIPE SETUP
# =====================================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

pose_options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=POSE_MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
    min_tracking_confidence=0.3
)


# =====================================================
# SHARED ESP32 DATA
# =====================================================

sensor_data = {
    "temperature": "--",
    "humidity": "--",
    "acc_x": "--",
    "acc_y": "--",
    "acc_z": "--",
    "total_acc": "--",
    "gyro_x": "--",
    "gyro_y": "--",
    "gyro_z": "--",
    "mpu_status": "WAITING",
    "pir": "WAITING",
    "connection": "CONNECTING"
}

data_lock = threading.Lock()
stop_reader = threading.Event()

# =========================================
# BUZZER SERIAL CONTROL
# =========================================

esp32_serial = None
serial_write_lock = threading.Lock()
buzzer_state = None
last_mobile_publish = 0

def send_buzzer_command(state):
    """
    Send a buzzer command to the ESP32.
    1 = ON
    0 = OFF
    """

    global buzzer_state

    command = b"1\n" if state else b"0\n"

    with serial_write_lock:
        connection = esp32_serial

        if connection is None or not connection.is_open:
            print("Buzzer command not sent: ESP32 is disconnected.")
            return False

        try:
            connection.write(command)
            buzzer_state = bool(state)

            print(
                "BUZZER:",
                "ON" if state else "OFF"
            )

            return True

        except Exception as error:
            print("Buzzer command error:", error)
            return False

# =====================================================
# ESP32 SERIAL READER
# =====================================================

def read_esp32():

    global esp32_serial

    esp32 = None

    try:
        esp32 = serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=1
        )
        with serial_write_lock:
            esp32_serial = esp32



        time.sleep(2)
        esp32.reset_input_buffer()

        with data_lock:
            sensor_data["connection"] = "CONNECTED"

        log_event(
            "ESP32_CONNECTED",
            f"Serial port {SERIAL_PORT}"
        )

        print("ESP32 connected on", SERIAL_PORT)

        while not stop_reader.is_set():

            line = esp32.readline().decode(
                "utf-8",
                errors="replace"
            ).strip()

            if not line:
                continue

            print("ESP32:", line)

            with data_lock:

                if line.startswith("MPU Acceleration X:"):
                    sensor_data["acc_x"] = line.split(":", 1)[1].strip()

                elif line.startswith("MPU Acceleration Y:"):
                    sensor_data["acc_y"] = line.split(":", 1)[1].strip()

                elif line.startswith("MPU Acceleration Z:"):
                    sensor_data["acc_z"] = line.split(":", 1)[1].strip()

                elif line.startswith("Total Acceleration:"):
                    sensor_data["total_acc"] = line.split(":", 1)[1].strip()

                elif line.startswith("Gyro X:"):
                    sensor_data["gyro_x"] = line.split(":", 1)[1].strip()

                elif line.startswith("Gyro Y:"):
                    sensor_data["gyro_y"] = line.split(":", 1)[1].strip()

                elif line.startswith("Gyro Z:"):
                    sensor_data["gyro_z"] = line.split(":", 1)[1].strip()

                elif line.startswith("MPU Status:"):
                    sensor_data["mpu_status"] = line.split(":", 1)[1].strip()

                elif line.startswith("Temperature:"):
                    sensor_data["temperature"] = line.split(":", 1)[1].strip()

                elif line.startswith("Humidity:"):
                    sensor_data["humidity"] = line.split(":", 1)[1].strip()

                elif line.startswith("PIR:"):
                    sensor_data["pir"] = line.split(":", 1)[1].strip()

    except Exception as error:

        with data_lock:
            sensor_data["connection"] = "ERROR"

        log_event(
            "ESP32_CONNECTION_ERROR",
            str(error)
        )

        print("ESP32 serial error:", error)
        print("Check COM4 and close Arduino Serial Monitor.")

    finally:

        with serial_write_lock:
            if esp32 is not None and esp32.is_open:
                esp32.close()

            if esp32_serial is esp32:
                esp32_serial = None

        # Record disconnection only if the program
        # was not intentionally stopped.
        if not stop_reader.is_set():

            with data_lock:
                sensor_data["connection"] = "DISCONNECTED"

            log_event(
                "ESP32_DISCONNECTED",
                "Serial reader stopped unexpectedly"
            )


# =====================================================
# HELPER FUNCTIONS
# =====================================================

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


def calculate_torso_angle(
    shoulder_x,
    shoulder_y,
    hip_x,
    hip_y
):

    dx = hip_x - shoulder_x
    dy = hip_y - shoulder_y

    return math.degrees(
        math.atan2(abs(dx), abs(dy))
    )


def draw_text(
    frame,
    text,
    x,
    y,
    color=(255, 255, 255),
    scale=0.55
):

    cv2.putText(
        frame,
        str(text),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA
    )


def extract_number(value):

    """Extract the first numeric value from a sensor reading."""

    if value == "--":
        return None

    match = re.search(
        r"[-+]?\d*\.?\d+",
        str(value)
    )

    if match:
        try:
            return float(match.group())
        except ValueError:
            return None

    return None
def publish_mobile_status(activity, fall_detected, data):
    global last_mobile_publish

    current_time = time.time()

    # Send updates once per second
    if current_time - last_mobile_publish < 1:
        return

    last_mobile_publish = current_time

    payload = {
        "activity": str(activity),
        "fall_detected": bool(fall_detected),
        "temperature": str(data["temperature"]),
        "humidity": str(data["humidity"]),
        "pir": str(data["pir"]),
        "connection": str(data["connection"])
    }

    try:
        request = urllib.request.Request(
            "http://127.0.0.1:8000/update",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=0.5) as response:
            if response.status == 200:
                print("Mobile dashboard updated.")

    except Exception as error:
        print("Mobile bridge update failed:", error)


# =====================================================
# STARTUP LOG
# =====================================================

log_event(
    "APPLICATION_STARTED",
    "Elderly Safe Smart Home monitoring started"
)


# =========================================
# USB WEBCAM INITIALIZATION
# =========================================

import cv2

CAMERA_INDEX = 2 # Try USB webcam first

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not camera.isOpened():
    camera.release()

    print("USB webcam not found at index 1.")
    print("Trying camera index 2...")

    camera = cv2.VideoCapture(
        2,
        cv2.CAP_DSHOW
    )

if not camera.isOpened():
    camera.release()

    print("Camera index 2 failed.")
    print("Trying camera index 0...")

    camera = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

if not camera.isOpened():
    camera.release()

    raise RuntimeError(
        "Could not open any camera. "
        "Check webcam connection and permissions."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera opened successfully.")


# =====================================================
# CALIBRATION AND FALL DETECTION
# =====================================================

start_time = time.time()
last_timestamp = 0

calibration_start = None

baseline_height = None
baseline_width = None
baseline_center_y = None

previous_center_y = None
previous_time = None

fall_candidate_start = None
fall_detected = False
fall_alert_start = None

CALIBRATION_DURATION = 5.0

DOWNWARD_SPEED_THRESHOLD = 0.45
BODY_WIDTH_RATIO = 1.25
BODY_HEIGHT_RATIO = 0.75
TORSO_ANGLE_THRESHOLD = 45

CONFIRM_TIME = 0.30
ALERT_DURATION = 5.0


# =====================================================
# EVENT CHANGE TRACKING
# =====================================================

previous_activity = None
previous_pir = None
previous_mpu_status = None
previous_temperature_warning = None
previous_humidity_warning = None
previous_connection = None

previous_fall_state = False

last_logged_fall = 0


# =====================================================
# START ESP32 THREAD
# =====================================================

reader_thread = threading.Thread(
    target=read_esp32,
    daemon=True
)

reader_thread.start()

print()
print("==============================================")
print("       ELDERLY SAFE SMART HOME")
print("==============================================")
print("AI Activity Detection: Enabled")
print("Camera Fall Detection: Enabled")
print("ESP32 Sensor Monitoring: Enabled")
print("Event Logging: Enabled")
print("Press Q to quit.")
print()


# =====================================================
# MAIN APPLICATION
# =====================================================

try:

    with PoseLandmarker.create_from_options(
        pose_options
    ) as landmarker:

        while True:

            ret, frame = camera.read()

            if not ret:
                print("Camera frame unavailable.")
                break

            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]
            current_time = time.time()

            activity = "NO PERSON"
            fall_condition = False

            # -----------------------------------------
            # CAMERA PROCESSING
            # -----------------------------------------

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (current_time - start_time) * 1000
            )

            if timestamp_ms <= last_timestamp:
                timestamp_ms = last_timestamp + 1

            last_timestamp = timestamp_ms

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # =========================================
            # PERSON DETECTED
            # =========================================

            if result.pose_landmarks:

                landmarks = result.pose_landmarks[0]

                points_x = []
                points_y = []

                for landmark in landmarks:

                    if landmark.visibility < 0.4:
                        continue

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    if 0 <= x < width and 0 <= y < height:

                        points_x.append(x)
                        points_y.append(y)

                        cv2.circle(
                            frame,
                            (x, y),
                            3,
                            (0, 255, 0),
                            -1
                        )

                # -------------------------------------
                # RANDOM FOREST ACTIVITY
                # -------------------------------------

                left_shoulder = landmarks[11]
                right_shoulder = landmarks[12]

                left_hip = landmarks[23]
                right_hip = landmarks[24]

                left_knee = landmarks[25]
                right_knee = landmarks[26]

                left_ankle = landmarks[27]
                right_ankle = landmarks[28]

                left_knee_angle = calculate_angle(
                    (left_hip.x, left_hip.y),
                    (left_knee.x, left_knee.y),
                    (left_ankle.x, left_ankle.y)
                )

                right_knee_angle = calculate_angle(
                    (right_hip.x, right_hip.y),
                    (right_knee.x, right_knee.y),
                    (right_ankle.x, right_ankle.y)
                )

                features = [
                    left_knee_angle,
                    right_knee_angle,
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
                    columns=FEATURE_NAMES
                )

                activity = str(
                    activity_model.predict(input_data)[0]
                )

                # Log only activity changes.
                if activity != previous_activity:

                    if activity != "NO PERSON":

                        log_event(
                            "ACTIVITY_CHANGED",
                            f"Activity: {activity}"
                        )

                    previous_activity = activity

                # =====================================
                # CAMERA FALL DETECTION
                # =====================================

                if len(points_x) > 10:

                    min_x = min(points_x)
                    max_x = max(points_x)
                    min_y = min(points_y)
                    max_y = max(points_y)

                    body_width = max_x - min_x
                    body_height = max_y - min_y

                    body_center_y = (
                        min_y + max_y
                    ) / 2

                    cv2.rectangle(
                        frame,
                        (min_x, min_y),
                        (max_x, max_y),
                        (255, 255, 0),
                        2
                    )

                    shoulder_x = (
                        left_shoulder.x
                        + right_shoulder.x
                    ) / 2

                    shoulder_y = (
                        left_shoulder.y
                        + right_shoulder.y
                    ) / 2

                    hip_x = (
                        left_hip.x
                        + right_hip.x
                    ) / 2

                    hip_y = (
                        left_hip.y
                        + right_hip.y
                    ) / 2

                    torso_angle = calculate_torso_angle(
                        shoulder_x,
                        shoulder_y,
                        hip_x,
                        hip_y
                    )

                    # Start calibration only when a
                    # person is visible.
                    if calibration_start is None:

                        calibration_start = current_time

                        baseline_height = float(body_height)
                        baseline_width = float(body_width)
                        baseline_center_y = float(body_center_y)

                        previous_center_y = body_center_y
                        previous_time = current_time

                    elapsed = (
                        current_time - calibration_start
                    )

                    if elapsed < CALIBRATION_DURATION:

                        baseline_height = (
                            0.90 * baseline_height
                            + 0.10 * body_height
                        )

                        baseline_width = (
                            0.90 * baseline_width
                            + 0.10 * body_width
                        )

                        baseline_center_y = (
                            0.90 * baseline_center_y
                            + 0.10 * body_center_y
                        )

                        draw_text(
                            frame,
                            "CALIBRATING...",
                            15,
                            115,
                            (0, 255, 255)
                        )

                    else:

                        height_ratio = (
                            body_height /
                            max(baseline_height, 1.0)
                        )

                        width_ratio = (
                            body_width /
                            max(baseline_width, 1.0)
                        )

                        downward_speed = 0.0

                        if previous_center_y is not None:

                            dt = (
                                current_time - previous_time
                            )

                            if dt > 0:

                                downward_speed = (
                                    body_center_y
                                    - previous_center_y
                                ) / dt

                        previous_center_y = body_center_y
                        previous_time = current_time

                        sudden_downward_motion = (
                            downward_speed
                            > DOWNWARD_SPEED_THRESHOLD
                        )

                        body_became_wide = (
                            width_ratio > BODY_WIDTH_RATIO
                        )

                        body_became_short = (
                            height_ratio < BODY_HEIGHT_RATIO
                        )

                        horizontal_posture = (
                            torso_angle
                            > TORSO_ANGLE_THRESHOLD
                        )

                        fall_condition = (
                            sudden_downward_motion
                            and horizontal_posture
                        ) or (
                            body_became_wide
                            and body_became_short
                            and horizontal_posture
                        )

                        # Confirm possible fall.
                        if fall_condition:

                            if fall_candidate_start is None:
                                fall_candidate_start = current_time

                            elif (
                                current_time
                                - fall_candidate_start
                                >= CONFIRM_TIME
                            ):

                                if not fall_detected:

                                    fall_detected = True
                                    fall_alert_start = current_time

                        elif not fall_detected:

                            fall_candidate_start = None

                        # Reset visible alert after timeout.
                        if (
                            fall_detected
                            and fall_alert_start is not None
                            and current_time - fall_alert_start
                            > ALERT_DURATION
                        ):

                            fall_detected = False
                            fall_candidate_start = None

                        # Log a newly confirmed possible fall.
                        if (
                            fall_detected
                            and not previous_fall_state
                            and current_time - last_logged_fall
                            > ALERT_DURATION
                        ):

                            log_event(
                                "POSSIBLE_FALL",
                                (
                                    f"Height Ratio={height_ratio:.2f}; "
                                    f"Width Ratio={width_ratio:.2f}; "
                                    f"Torso Angle={torso_angle:.1f}"
                                )
                            )

                            last_logged_fall = current_time

                            # =========================================
                            # BUZZER CONTROL ON FALL STATE CHANGES
                            # =========================================

                        if fall_detected != previous_fall_state:

                            if fall_detected:
                                send_buzzer_command(True)

                            else:
                                send_buzzer_command(False)

                        previous_fall_state = fall_detected

                        

                        # Display measurements.
                        draw_text(
                            frame,
                            f"Height Ratio: {height_ratio:.2f}",
                            15,
                            30
                        )

                        draw_text(
                            frame,
                            f"Width Ratio: {width_ratio:.2f}",
                            15,
                            55
                        )

                        draw_text(
                            frame,
                            f"Torso Angle: {torso_angle:.1f}",
                            15,
                            80
                        )

                        if fall_detected:

                            draw_text(
                                frame,
                                "!!! POSSIBLE FALL !!!",
                                15,
                                115,
                                (0, 0, 255),
                                0.8
                            )

                        elif fall_condition:

                            draw_text(
                                frame,
                                "FALL-LIKE MOVEMENT",
                                15,
                                115,
                                (0, 165, 255)
                            )

                        else:

                            draw_text(
                                frame,
                                "Camera Status: NORMAL",
                                15,
                                115,
                                (0, 255, 0)
                            )

            else:

                # Preserve calibration if the person
                # temporarily leaves the camera view.
                draw_text(
                    frame,
                    "NO PERSON DETECTED",
                    15,
                    30,
                    (0, 0, 255)
                )

                draw_text(
                    frame,
                    "AI Activity: NO PERSON",
                    330,
                    30,
                    (0, 0, 255),
                    0.65
                )

                if previous_activity != "NO PERSON":

                    log_event(
                        "PERSON_NOT_DETECTED",
                        "Pose landmarks unavailable"
                    )

                previous_activity = "NO PERSON"

            # =========================================
            # AI ACTIVITY DISPLAY
            # =========================================

            if result.pose_landmarks:

                draw_text(
                    frame,
                    f"AI Activity: {activity}",
                    330,
                    30,
                    (0, 255, 0),
                    0.65
                )

            # =========================================
            # ESP32 DATA
            # =========================================

            with data_lock:
                data = sensor_data.copy()
                publish_mobile_status(
    activity,
    fall_detected,
    data
)

            # -----------------------------------------
            # CONNECTION CHANGE LOGGING
            # -----------------------------------------

            connection = data["connection"]

            if connection != previous_connection:

                if previous_connection is not None:

                    log_event(
                        "ESP32_CONNECTION_CHANGED",
                        f"{previous_connection} -> {connection}"
                    )

                previous_connection = connection

            # -----------------------------------------
            # PIR MOTION CHANGE LOGGING
            # -----------------------------------------

            pir = data["pir"].strip().upper()

            if pir != "WAITING" and pir != previous_pir:

                if "MOTION" in pir and "NO MOTION" not in pir:

                    log_event(
                        "PIR_MOTION_DETECTED",
                        pir
                    )

                elif "NO MOTION" in pir:

                    log_event(
                        "PIR_MOTION_STOPPED",
                        pir
                    )

                previous_pir = pir

            # -----------------------------------------
            # MPU STATUS CHANGE LOGGING
            # -----------------------------------------

            mpu_status = data["mpu_status"].strip().upper()

            if (
                mpu_status not in ("WAITING", "--")
                and mpu_status != previous_mpu_status
            ):

                if mpu_status != "NORMAL":

                    log_event(
                        "MPU_WARNING",
                        mpu_status
                    )

                previous_mpu_status = mpu_status

            # -----------------------------------------
            # TEMPERATURE WARNING LOGGING
            # -----------------------------------------

            temperature = extract_number(data["temperature"])

            if temperature is not None:

                if temperature > TEMP_HIGH:
                    temperature_warning = "HIGH"

                elif temperature < TEMP_LOW:
                    temperature_warning = "LOW"

                else:
                    temperature_warning = "NORMAL"

                if (
                    temperature_warning
                    != previous_temperature_warning
                ):

                    if temperature_warning != "NORMAL":

                        log_event(
                            "TEMPERATURE_WARNING",
                            (
                                f"{temperature_warning}: "
                                f"{temperature:.1f} C"
                            )
                        )

                    elif previous_temperature_warning in (
                        "HIGH",
                        "LOW"
                    ):

                        log_event(
                            "TEMPERATURE_NORMAL",
                            f"{temperature:.1f} C"
                        )

                    previous_temperature_warning = temperature_warning

            # -----------------------------------------
            # HUMIDITY WARNING LOGGING
            # -----------------------------------------

            humidity = extract_number(data["humidity"])

            if humidity is not None:

                if humidity > HUMIDITY_HIGH:
                    humidity_warning = "HIGH"

                elif humidity < HUMIDITY_LOW:
                    humidity_warning = "LOW"

                else:
                    humidity_warning = "NORMAL"

                if (
                    humidity_warning
                    != previous_humidity_warning
                ):

                    if humidity_warning != "NORMAL":

                        log_event(
                            "HUMIDITY_WARNING",
                            (
                                f"{humidity_warning}: "
                                f"{humidity:.1f} %"
                            )
                        )

                    elif previous_humidity_warning in (
                        "HIGH",
                        "LOW"
                    ):

                        log_event(
                            "HUMIDITY_NORMAL",
                            f"{humidity:.1f} %"
                        )

                    previous_humidity_warning = humidity_warning

            # =========================================
            # DASHBOARD
            # =========================================

            panel_x = 15
            panel_y = 155

            draw_text(
                frame,
                "ESP32 SENSOR MONITOR",
                panel_x,
                panel_y,
                (0, 255, 255),
                0.65
            )

            draw_text(
                frame,
                f"Connection: {data['connection']}",
                panel_x,
                panel_y + 25
            )

            draw_text(
                frame,
                f"Temperature: {data['temperature']}",
                panel_x,
                panel_y + 48
            )

            draw_text(
                frame,
                f"Humidity: {data['humidity']}",
                panel_x,
                panel_y + 71
            )

            draw_text(
                frame,
                f"MPU: {data['mpu_status']}",
                panel_x,
                panel_y + 94
            )

            draw_text(
                frame,
                f"Acceleration X: {data['acc_x']}",
                panel_x,
                panel_y + 117
            )

            draw_text(
                frame,
                f"Acceleration Y: {data['acc_y']}",
                panel_x,
                panel_y + 140
            )

            draw_text(
                frame,
                f"Acceleration Z: {data['acc_z']}",
                panel_x,
                panel_y + 163
            )

            draw_text(
                frame,
                f"Total Acceleration: {data['total_acc']}",
                panel_x,
                panel_y + 186
            )

            draw_text(
                frame,
                f"PIR: {data['pir']}",
                panel_x,
                panel_y + 209
            )

            draw_text(
                frame,
                "Elderly Safe Smart Home",
                15,
                height - 15
            )

            # -----------------------------------------
            # SHOW MONITOR
            # -----------------------------------------

            cv2.imshow(
                "Elderly Safe Smart Home - Unified Monitor",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    stop_reader.set()

    camera.release()

    cv2.destroyAllWindows()

    log_event(
        "APPLICATION_STOPPED",
        "Unified monitoring application closed"
    )

    print("Unified monitoring application stopped.")