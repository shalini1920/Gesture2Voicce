import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pyttsx3
import time
import threading

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("gesture_model_v2.keras")
actions = np.array([
    'hello',
    'thank_you',
    'yes',
    'no',
    'name',
    'smile',
    'not_understood',
    'great',
    'help',
    'happy'
])

# =========================
# SPEAK FUNCTION (FINAL FIX)
# =========================
def speak(text):
    engine = pyttsx3.init()   # 🔥 new engine every time
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[1].id if len(voices) > 1 else voices[0].id)
    engine.setProperty('rate', 140)
    engine.setProperty('volume', 1.0)

    engine.say(text)
    engine.runAndWait()
    engine.stop()

# =========================
# MEDIAPIPE
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# =========================
# VARIABLES
# =========================
sequence = []
predictions = []
sentence = []

last_spoken_time = 0
last_word = ""

threshold = 0.90

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not working")
    exit()

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    keypoints = []
    hand_detected = False

    # HAND DETECTION
    if results.multi_hand_landmarks:
        hand_detected = True

        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks,
                                   mp_hands.HAND_CONNECTIONS)

            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])

    # FIX SIZE = 126
    if len(keypoints) < 126:
        keypoints.extend([0] * (126 - len(keypoints)))
    elif len(keypoints) > 126:
        keypoints = keypoints[:126]

    keypoints = np.array(keypoints)

    # BUILD SEQUENCE
    if hand_detected:
        sequence.append(keypoints)
        sequence = sequence[-20:]
    else:
        sequence = []
        predictions = []

    # =========================
    # PREDICTION
    # =========================
    if len(sequence) == 20:
        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]

        predicted = actions[np.argmax(res)]
        confidence = np.max(res)

        print(predicted, confidence)

        if confidence > threshold:
            predictions.append(np.argmax(res))
            predictions = predictions[-8:]

            # STABLE PREDICTION
            if len(set(predictions)) == 1:

                current_time = time.time()

                # 🔥 IMPORTANT FIX (prevents repeat & allows new words)
                if predicted != last_word and current_time - last_spoken_time > 1:

                    sentence = [predicted]

                    print("🔊 Speaking:", predicted)

                    # THREAD VOICE
                    threading.Thread(
                        target=speak,
                        args=(predicted.replace("_", " "),)
                    ).start()

                    last_word = predicted
                    last_spoken_time = current_time

                    predictions = []

    # =========================
    # UI DISPLAY
    # =========================
    cv2.rectangle(frame, (0, 0), (640, 80), (30, 30, 30), -1)

    display_text = ' '.join(sentence).upper()

    # Shadow
    cv2.putText(frame, display_text, (12, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4)

    # Main text
    cv2.putText(frame, display_text, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)

    # Instruction
    if not hand_detected:
        cv2.putText(frame, "SHOW HAND", (180, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Gesture to Voice", frame)

    # EXIT
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()