import numpy as np
import os
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.model_selection import train_test_split

# Dataset path
DATA_PATH = "dataset"

# Actions (labels)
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

print("ACTIONS:", actions)
print("TOTAL ACTIONS:", len(actions))

# Parameters
no_sequences = 30
sequence_length = 20

# Label map
label_map = {label: num for num, label in enumerate(actions)}

# Load data
sequences, labels = [], []

for action in actions:
    for sequence in range(no_sequences):
        window = []

        for frame_num in range(sequence_length):
            file_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")

            # Skip if file missing
            if not os.path.exists(file_path):
                print(f"Missing file: {file_path}")
                break

            res = np.load(file_path)

            # Ensure correct shape (126 keypoints)
            if res.shape[0] != 126:
                print(f"Skipping wrong shape: {file_path} -> {res.shape}")
                break

            window.append(res)

        # Only store full valid sequences
        if len(window) == sequence_length:
            sequences.append(window)
            labels.append(label_map[action])

# Convert to numpy
X = np.array(sequences, dtype=np.float32)
y = to_categorical(labels).astype(int)

print("Total sequences loaded:", len(X))
print("X shape:", X.shape)
print("y shape:", y.shape)

# Safety check
if len(X) == 0:
    raise ValueError("No valid sequences found. Check your dataset!")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = Sequential()

model.add(LSTM(64, return_sequences=True, activation='relu',
               input_shape=(sequence_length, X.shape[2])))

model.add(LSTM(128, return_sequences=False, activation='relu'))

model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(X_train, y_train, epochs=200, validation_data=(X_test, y_test))

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc * 100:.2f}%")

# Save model
model.save("gesture_model.h5")

print("✅ Model trained and saved as gesture_model.h5")