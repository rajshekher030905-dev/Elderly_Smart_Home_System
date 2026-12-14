import cv2
import mediapipe as mp
import math
import time


# =========================================================
# MEDIAPIPE
# =========================================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "models/pose_landmarker_full.task"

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

landmarker = PoseLandmarker.create_from_options(options)


# =========================================================
# CAMERA
# =========================================================

camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera could not be opened!")
    exit()

print()
print("==============================================")
print("       FULL BODY FALL DETECTION TEST")
print("==============================================")
print()
print("Stand normally for 5 seconds.")
print("Then perform a CONTROLLED fall-like movement.")
print()
print("Press Q to quit.")
print()


# =========================================================
# VARIABLES
# =========================================================

start_time = time.time()
last_timestamp = 0

baseline_height = None
baseline_width = None
baseline_center_y = None

previous_center_y = None
previous_time = None

calibration_start = time.time()

fall_candidate_start = None
fall_detected = False
fall_alert_start = None


# =========================================================
# THRESHOLDS
# =========================================================

# Minimum sudden downward movement
DOWNWARD_SPEED_THRESHOLD = 0.45

# Body must become wider relative to standing
BODY_WIDTH_RATIO = 1.25

# Body height must decrease
BODY_HEIGHT_RATIO = 0.75

# Torso angle
TORSO_ANGLE_THRESHOLD = 45

# Condition must remain for this long
CONFIRM_TIME = 0.30

# Alert remains visible
ALERT_DURATION = 5.0


# =========================================================
# FUNCTION
# =========================================================

def calculate_torso_angle(shoulder_x, shoulder_y,
                          hip_x, hip_y):

    dx = hip_x - shoulder_x
    dy = hip_y - shoulder_y

    angle = math.degrees(
        math.atan2(
            abs(dx),
            abs(dy)
        )
    )

    return angle


# =========================================================
# MAIN LOOP
# =========================================================

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Failed to read camera!")
            break


        # Mirror image
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape


        # =================================================
        # CONVERT IMAGE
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
            (time.time() - start_time) * 1000
        )

        if timestamp_ms <= last_timestamp:
            timestamp_ms = last_timestamp + 1

        last_timestamp = timestamp_ms


        # =================================================
        # POSE
        # =================================================

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )


        current_time = time.time()


        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]


            # =================================================
            # DRAW LANDMARKS
            # =================================================

            points_x = []
            points_y = []


            for landmark in landmarks:

                if landmark.visibility < 0.4:
                    continue

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                if (
                    0 <= x < width
                    and 0 <= y < height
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

                body_width = max_x - min_x
                body_height = max_y - min_y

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
                # BODY CENTER
                # =================================================

                cv2.circle(
                    frame,
                    (
                        int((min_x + max_x) / 2),
                        int(body_center_y)
                    ),
                    7,
                    (255, 0, 255),
                    -1
                )


                # =================================================
                # TORSO
                # =================================================

                left_shoulder = landmarks[11]
                right_shoulder = landmarks[12]

                left_hip = landmarks[23]
                right_hip = landmarks[24]


                shoulder_x = (
                    left_shoulder.x +
                    right_shoulder.x
                ) / 2

                shoulder_y = (
                    left_shoulder.y +
                    right_shoulder.y
                ) / 2


                hip_x = (
                    left_hip.x +
                    right_hip.x
                ) / 2

                hip_y = (
                    left_hip.y +
                    right_hip.y
                ) / 2


                torso_angle = calculate_torso_angle(
                    shoulder_x,
                    shoulder_y,
                    hip_x,
                    hip_y
                )


                # =================================================
                # CALIBRATION
                # =================================================

                elapsed = (
                    current_time -
                    calibration_start
                )


                if elapsed < 5:

                    # Establish normal standing values

                    if baseline_height is None:

                        baseline_height = body_height
                        baseline_width = body_width
                        baseline_center_y = body_center_y

                    else:

                        baseline_height = (
                            0.95 * baseline_height
                            + 0.05 * body_height
                        )

                        baseline_width = (
                            0.95 * baseline_width
                            + 0.05 * body_width
                        )

                        baseline_center_y = (
                            0.95 * baseline_center_y
                            + 0.05 * body_center_y
                        )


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
                    # BODY RATIOS
                    # =================================================

                    height_ratio = (
                        body_height /
                        max(baseline_height, 1)
                    )

                    width_ratio = (
                        body_width /
                        max(baseline_width, 1)
                    )


                    # =================================================
                    # DOWNWARD SPEED
                    # =================================================

                    downward_speed = 0.0

                    if previous_center_y is not None:

                        dt = (
                            current_time -
                            previous_time
                        )

                        if dt > 0:

                            downward_speed = (
                                body_center_y -
                                previous_center_y
                            ) / dt


                    previous_center_y = body_center_y
                    previous_time = current_time


                    # =================================================
                    # CONDITIONS
                    # =================================================

                    sudden_downward_motion = (
                        downward_speed >
                        DOWNWARD_SPEED_THRESHOLD
                    )


                    body_became_wide = (
                        width_ratio >
                        BODY_WIDTH_RATIO
                    )


                    body_became_short = (
                        height_ratio <
                        BODY_HEIGHT_RATIO
                    )


                    horizontal_posture = (
                        torso_angle >
                        TORSO_ANGLE_THRESHOLD
                    )


                    # =================================================
                    # FALL CONDITION
                    # =================================================

                    fall_condition = (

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
                    # FALL CONFIRMATION
                    # =================================================

                    if fall_condition:

                        if fall_candidate_start is None:

                            fall_candidate_start = (
                                current_time
                            )

                        elif (
                            current_time -
                            fall_candidate_start
                            >= CONFIRM_TIME
                        ):

                            fall_detected = True
                            fall_alert_start = (
                                current_time
                            )

                    else:

                        if not fall_detected:

                            fall_candidate_start = None


                    # =================================================
                    # RESET AFTER 5 SEC
                    # =================================================

                    if fall_detected:

                        if (
                            current_time -
                            fall_alert_start
                            > ALERT_DURATION
                        ):

                            fall_detected = False
                            fall_candidate_start = None


                    # =================================================
                    # DISPLAY VALUES
                    # =================================================

                    cv2.putText(
                        frame,
                        "Body Height: "
                        + f"{body_height:.0f}",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )


                    cv2.putText(
                        frame,
                        "Body Width: "
                        + f"{body_width:.0f}",
                        (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )


                    cv2.putText(
                        frame,
                        "Height Ratio: "
                        + f"{height_ratio:.2f}",
                        (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )


                    cv2.putText(
                        frame,
                        "Width Ratio: "
                        + f"{width_ratio:.2f}",
                        (20, 125),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )


                    cv2.putText(
                        frame,
                        "Torso Angle: "
                        + f"{torso_angle:.1f}",
                        (20, 155),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )


                    # =================================================
                    # STATUS
                    # =================================================

                    if fall_detected:

                        cv2.putText(
                            frame,
                            "!!! POSSIBLE FALL !!!",
                            (20, 205),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 0, 255),
                            3
                        )

                        cv2.putText(
                            frame,
                            "CHECK PERSON IMMEDIATELY",
                            (20, 245),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )

                    elif fall_condition:

                        cv2.putText(
                            frame,
                            "FALL-LIKE MOVEMENT",
                            (20, 205),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            (0, 165, 255),
                            2
                        )

                    else:

                        cv2.putText(
                            frame,
                            "Status: NORMAL",
                            (20, 205),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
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
            "Full Body Fall Detection",
            frame
        )


        # =================================================
        # QUIT
        # =================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    camera.release()

    landmarker.close()

    cv2.destroyAllWindows()

    print()
    print("Fall detection test closed.")