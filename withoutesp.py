import cv2
import mediapipe as mp
import math
import time
import requests


# ==========================================
# MediaPipe Face Mesh Initialization
# ==========================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================================
# Eye Landmark Indices
# ==========================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ==========================================
# Threshold Values
# ==========================================

EAR_THRESHOLD = 0.40
EYE_CLOSED_TIME = 2.0

SIDE_THRESHOLD = 30
DISTRACTION_TIME = 2.0

# Sleep Detection
SLEEP_TIME_THRESHOLD = 8

# Yawn Detection
YAWN_THRESHOLD = 25
YAWN_TIME = 2.5

# Head up/down detection
UP_THRESHOLD = -20
DOWN_THRESHOLD = 60

# ==========================================
# Global State Variables
# ==========================================

eyes_closed_start = None
warning_printed = False
sleep_detected = False

distraction_start = None
distraction_warning = False

yawn_start = None
yawn_count = 0
yawn_detected = False

avg_ear = 0.0  # so the EAR overlay never crashes before first detection

# ==========================================
# Utility Functions
# ==========================================


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def mouth_opening(landmarks):
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    return distance(upper_lip, lower_lip)


def eye_aspect_ratio(landmarks, eye):
    p1 = landmarks[eye[0]]
    p2 = landmarks[eye[1]]
    p3 = landmarks[eye[2]]
    p4 = landmarks[eye[3]]
    p5 = landmarks[eye[4]]
    p6 = landmarks[eye[5]]

    vertical1 = distance(p2, p5)
    vertical2 = distance(p3, p6)
    horizontal = distance(p1, p4)

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear


def reset_all_states():
    """Reset every tracked state. Called whenever no face is detected."""
    global eyes_closed_start, warning_printed, sleep_detected
    global distraction_start, distraction_warning
    global yawn_start, yawn_detected

    eyes_closed_start = None
    warning_printed = False
    sleep_detected = False

    distraction_start = None
    distraction_warning = False

    yawn_start = None
    yawn_detected = False


# ==========================================
# Camera Initialization
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to open camera.")
    exit()

print("Camera Started Successfully")

# ==========================================
# Main Loop
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame.")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # ==========================================
    # Face Detected
    # ==========================================

    if results.multi_face_landmarks:

        face = results.multi_face_landmarks[0]
        landmarks = []

        # Convert normalized landmarks to pixels
        for lm in face.landmark:
            x = int(lm.x * w)
            y = int(lm.y * h)
            landmarks.append((x, y))

        # ==========================================
        # Head Pose: Up / Down / Left / Right
        # ==========================================

        nose = landmarks[1]
        left_eye_corner = landmarks[33]
        right_eye_corner = landmarks[263]

        eye_center_x = (left_eye_corner[0] + right_eye_corner[0]) / 2
        eye_center_y = (left_eye_corner[1] + right_eye_corner[1]) / 2

        offset = nose[0] - eye_center_x
        vertical_offset = nose[1] - eye_center_y

        cv2.putText(frame, f"Offset : {int(offset)}", (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Vertical : {int(vertical_offset)}", (20, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if vertical_offset > DOWN_THRESHOLD:
            cv2.putText(frame, "LOOKING DOWN", (20, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif vertical_offset < UP_THRESHOLD:
            cv2.putText(frame, "LOOKING UP", (20, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "LOOKING STRAIGHT", (20, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # ==========================================
        # Looking Right / Left / Straight (Distraction)
        # ==========================================

        if offset > SIDE_THRESHOLD:
            cv2.putText(frame, "LOOKING RIGHT", (20, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if distraction_start is None:
                distraction_start = time.time()

        elif offset < -SIDE_THRESHOLD:
            cv2.putText(frame, "LOOKING LEFT", (20, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if distraction_start is None:
                distraction_start = time.time()

        else:
            distraction_start = None
            distraction_warning = False

        # Distraction Timer
        if distraction_start is not None:
            distraction_elapsed = time.time() - distraction_start

            if distraction_elapsed >= DISTRACTION_TIME:
                cv2.putText(frame, "DISTRACTION WARNING!", (20, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if not distraction_warning:
                    print("WARNING : Driver is looking away!")
                    distraction_warning = True
                    # Future ESP command
                    # send_command("BUZZER")

        # ==========================================
        # Eye Aspect Ratio Calculation
        # ==========================================

        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
        avg_ear = (left_ear + right_ear) / 2

        # ==========================================
        # Yawn Detection
        # ==========================================

        mouth_distance = mouth_opening(landmarks)

        cv2.putText(frame, f"Mouth : {int(mouth_distance)}", (20, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if mouth_distance > YAWN_THRESHOLD:
            cv2.putText(frame, "YAWNING...", (20, 340),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            if yawn_start is None:
                yawn_start = time.time()

            yawn_duration = time.time() - yawn_start

            if yawn_duration >= YAWN_TIME and not yawn_detected:
                yawn_count += 1
                print(f"You took yawn number {yawn_count}")
                yawn_detected = True

                # Future ESP command
                # send_command("BUZZER")

                if yawn_count >= 5:
                    print("DRIVER FATIGUE DETECTED!")

        else:
            yawn_start = None
            yawn_detected = False

        cv2.putText(frame, f"Yawns : {yawn_count}", (20, 380),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # ==========================================
        # Drowsiness / Sleep Detection
        # ==========================================

        if avg_ear < EAR_THRESHOLD:
            cv2.putText(frame, "EYES CLOSED", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            if eyes_closed_start is None:
                eyes_closed_start = time.time()

            closed_time = time.time() - eyes_closed_start

            cv2.putText(frame, f"Closed : {closed_time:.1f}s", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            if closed_time >= EYE_CLOSED_TIME:
                cv2.putText(frame, "DROWSINESS WARNING!", (20, 160),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if not warning_printed:
                    print("WARNING : Driver appears drowsy!")
                    warning_printed = True
                    # Future ESP command
                    # send_command("BUZZER")

            # Sleep Detection
            if closed_time >= SLEEP_TIME_THRESHOLD:
                cv2.putText(frame, "STOP CAR", (20, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if not sleep_detected:
                    print("STOP CAR - DRIVER SLEEPING")
                    sleep_detected = True
                    # Future ESP command
                    # send_command("STOP")

        else:
            eyes_closed_start = None
            warning_printed = False
            sleep_detected = False

            cv2.putText(frame, "EYES OPEN", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # ==========================================
        # Draw Eye Landmarks
        # ==========================================

        for idx in LEFT_EYE:
            cv2.circle(frame, landmarks[idx], 2, (255, 0, 0), -1)

        for idx in RIGHT_EYE:
            cv2.circle(frame, landmarks[idx], 2, (255, 0, 0), -1)

        # EAR overlay (only meaningful once a face has been seen)
        cv2.putText(frame, f"EAR : {avg_ear:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # ==========================================
    # No Face Detected
    # ==========================================

    else:
        cv2.putText(frame, "NO FACE DETECTED", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        reset_all_states()

    # ==========================================
    # Show Frame
    # ==========================================

    cv2.imshow("Driver Monitoring System", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# ==========================================
# Cleanup
# ==========================================

cap.release()
cv2.destroyAllWindows()