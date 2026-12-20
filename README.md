
# Gesture2Voice

### Vision-Based Real-Time Recognition of Indian Sign Language

Gesture2Voice is a computer vision and deep learning application that recognizes hand gestures through a webcam and converts recognized gestures into text and speech.

## Project Partners
- Shalini
- Saranya

## Technologies Used

### Backend
- Python
- FastAPI
- TensorFlow / Keras
- MediaPipe
- OpenCV
- NumPy

### Frontend
- React
- Vite
- JavaScript
- CSS
- Lucide React

## Features
- Real-time webcam-based hand gesture recognition
- Hand landmark detection and skeleton visualization
- LSTM-based gesture classification
- Gesture-to-text conversion
- Text-to-speech output
- Recognition history
- Voice and confidence settings
- Two-hand landmark support

## Current Model Details
- Model: gesture_model_v2.keras
- Architecture: LSTM
- Input shape: (20, 126)
- Currently supported gestures: 10

## Project Structure

```text
Gesture2Voice/
├── backend.py
├── gesture_model_v2.keras
├── requirements.txt
├── runtime.txt
└── frontend/
    ├── src/
    ├── public/
    ├── package.json
    └── vite.config.js
```

## Running Locally

### Backend

```bash
pip install -r requirements.txt
uvicorn backend:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Deployment

- Backend: Render Web Service
- Frontend: Render Static Site

## Future Improvements
- Expand vocabulary to 20 gestures
- Improve dynamic hand movement recognition
- Improve recognition accuracy
- Support more complex sign sequences
