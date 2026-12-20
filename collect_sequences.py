
import cv2
import mediapipe as mp
import os
import numpy as np

# Gesture settings
action = "great"
sequences_to_collect = [3]

# HELLO requires two hands; other gestures require one
minimum_hands = 2 if action == "hello" else 1

sequence_length = 20
DATA_PATH = "Dataset_New"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

for sequence in sequences_to_collect:

    folder = os.path.join(DATA_PATH, action, str(sequence))
    os.makedirs(folder, exist_ok=True)

    frame_num = 0

    print(f"Collecting {action}, sequence {sequence}")

    while frame_num < sequence_length:

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        keypoints = []

        detected_hands = (
            len(results.multi_hand_landmarks)
            if results.multi_hand_landmarks else 0
        )

        if detected_hands >= minimum_hands:

            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                for lm in hand_landmarks.landmark:
                    keypoints.extend([lm.x, lm.y, lm.z])

            keypoints = keypoints[:126]
            keypoints.extend([0] * (126 - len(keypoints)))

            np.save(
                os.path.join(folder, f"{frame_num}.npy"),
                np.array(keypoints, dtype=np.float32)
            )

            frame_num += 1

            status = f"Valid frames: {frame_num}/{sequence_length}"

        else:
            status = f"Show {minimum_hands} hand(s) clearly"

        cv2.putText(
            frame, f"Gesture: {action}", (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2
        )

        cv2.putText(
            frame, status, (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )

        cv2.imshow("Recollecting Data", frame)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    if frame_num < sequence_length:
        print(f"Sequence {sequence} incomplete")
        break

    print(f"Sequence {sequence} completed!")

cap.release()
hands.close()
cv2.destroyAllWindows()
