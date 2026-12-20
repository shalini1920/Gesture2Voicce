
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import mediapipe as mp
import numpy as np

# Load trained Gesture2Voice model
model = tf.keras.models.load_model("gesture_model_v2.keras")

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

# Initialize FastAPI
app = FastAPI(title="Gesture2Voice API")

# Allow React frontend to communicate with Python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize MediaPipe
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

@app.get("/")
def home():
    return {
        "message": "Gesture2Voice API is running!",
        "model": "gesture_model_v2.keras",
        "gestures_supported": len(actions)
    }

from fastapi import File, UploadFile
import cv2
import io

@app.post("/predict")
async def predict_gesture(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image_array = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "Invalid image"}

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if not results.multi_hand_landmarks:
        return {
            "detected": False,
            "message": "No hand detected"
        }

    keypoints = []
    landmark_data = []

    for hand_landmarks in results.multi_hand_landmarks:
        hand_points = []

        for landmark in hand_landmarks.landmark:
            keypoints.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

            hand_points.append({
                "x": landmark.x,
                "y": landmark.y
            })

        landmark_data.append(hand_points)

    keypoints = keypoints[:126]

    if len(keypoints) < 126:
        keypoints.extend([0] * (126 - len(keypoints)))

    prediction = model.predict(np.array([keypoints]), verbose=0)
    predicted_index = int(np.argmax(prediction[0]))

    return {
        "detected": True,
        "message": "Hand detected",
        "gesture": actions[predicted_index],
        "confidence": float(prediction[0][predicted_index]),
        "features": len(keypoints),
        "landmarks": landmark_data
    }

