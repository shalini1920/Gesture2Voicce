
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import tensorflow as tf
import mediapipe as mp
import numpy as np
import cv2

from collections import deque


# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "gesture_model_v2_compatible.h5"

SEQUENCE_LENGTH = 20
FEATURES = 126

actions = [
    "hello",
    "thank_you",
    "yes",
    "no",
    "name",
    "smile",
    "not_understood",
    "great",
    "help",
    "happy"
]


# =====================================
# LOAD MODEL
# =====================================

model = tf.keras.models.load_model(MODEL_PATH)

print("Gesture2Voice model loaded!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)


# =====================================
# FASTAPI
# =====================================

app = FastAPI(title="Gesture2Voice API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://YOUR-FRONTEND-NAME.onrender.com"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================
# MEDIAPIPE
# =====================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Skeleton connections for React
HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17]
]

# Store the latest 20 frames
sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)


# =====================================
# HOME
# =====================================

@app.get("/")
def home():
    return {
        "message": "Gesture2Voice API is running!",
        "model": MODEL_PATH,
        "gestures_supported": len(actions),
        "sequence_length": SEQUENCE_LENGTH,
        "features": FEATURES
    }


# =====================================
# RESET SEQUENCE
# =====================================

@app.post("/reset")
def reset_sequence():
    sequence_buffer.clear()

    return {
        "message": "Sequence buffer cleared"
    }


# =====================================
# LIVE GESTURE PREDICTION
# =====================================

@app.post("/predict")
async def predict_gesture(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image_array = np.frombuffer(image_bytes, np.uint8)

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return {
            "detected": False,
            "message": "Invalid image"
        }

    # Match training collection preprocessing
    frame = cv2.flip(frame, 1)

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(frame_rgb)

    # No hand detected
    if not results.multi_hand_landmarks:

        sequence_buffer.clear()

        return {
            "detected": False,
            "ready": False,
            "message": "No hand detected",
            "frames_collected": 0,
            "gesture": None,
            "confidence": 0,
            "landmarks": []
        }

    keypoints = []
    landmark_data = []

    # Extract landmarks exactly as in collection script
    for hand_landmarks in results.multi_hand_landmarks:

        hand_points = []

        for landmark in hand_landmarks.landmark:

            keypoints.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

            hand_points.append({
                "x": float(landmark.x),
                "y": float(landmark.y)
            })

        landmark_data.append(hand_points)

    # Match the training feature preparation
    keypoints = keypoints[:FEATURES]

    keypoints.extend(
        [0] * (FEATURES - len(keypoints))
    )

    frame_features = np.array(
        keypoints,
        dtype=np.float32
    )

    # Add current frame
    sequence_buffer.append(frame_features)

    frames_collected = len(sequence_buffer)

    # Wait for 20 frames
    if frames_collected < SEQUENCE_LENGTH:

        return {
            "detected": True,
            "ready": False,
            "message": "Collecting frames",
            "frames_collected": frames_collected,
            "gesture": None,
            "confidence": 0,
            "landmarks": landmark_data,
            "connections": HAND_CONNECTIONS
        }

    # Prepare LSTM input: (1, 20, 126)
    input_sequence = np.expand_dims(
        np.array(sequence_buffer, dtype=np.float32),
        axis=0
    )

    # Predict gesture
    prediction = model.predict(
        input_sequence,
        verbose=0
    )

    predicted_index = int(
        np.argmax(prediction[0])
    )

    confidence = float(
        prediction[0][predicted_index]
    )

    return {
        "detected": True,
        "ready": True,
        "message": "Prediction completed",
        "frames_collected": frames_collected,
        "gesture": actions[predicted_index],
        "confidence": confidence,
        "landmarks": landmark_data,
        "connections": HAND_CONNECTIONS
    }


# =====================================
# CLEANUP
# =====================================

@app.on_event("shutdown")
def cleanup():
    hands.close()
