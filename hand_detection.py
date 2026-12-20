import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)  # detect BOTH hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Store previous position
prev_x, prev_y = 0, 0

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # mirror view
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get index finger tip (landmark 8)
            h, w, c = img.shape
            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)

            # Draw point
            cv2.circle(img, (x, y), 10, (0, 255, 0), -1)

            # Detect movement
            if prev_x != 0 and prev_y != 0:
                dx = x - prev_x
                dy = y - prev_y

                direction = ""

                if abs(dx) > abs(dy):
                    if dx > 20:
                        direction = "Moving Right ➡"
                    elif dx < -20:
                        direction = "Moving Left ⬅"
                else:
                    if dy > 20:
                        direction = "Moving Down ⬇"
                    elif dy < -20:
                        direction = "Moving Up ⬆"

                if direction != "":
                    cv2.putText(img, direction, (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            prev_x, prev_y = x, y

    cv2.imshow("Hand + Movement Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()