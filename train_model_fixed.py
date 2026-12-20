
import os
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =====================================
# CONFIGURATION
# =====================================

DATA_PATH = "Dataset_New"

ACTIONS = [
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

NO_SEQUENCES = 30
SEQUENCE_LENGTH = 20
FEATURES = 126

MODEL_PATH = "gesture_model_v2.keras"

np.random.seed(42)
tf.random.set_seed(42)

# =====================================
# LOAD DATASET
# =====================================

sequences = []
labels = []

print("\nLoading gesture dataset...\n")

for label_index, action in enumerate(ACTIONS):

    valid_count = 0
    skipped_count = 0

    for sequence in range(NO_SEQUENCES):

        window = []
        valid_sequence = True

        for frame_num in range(SEQUENCE_LENGTH):

            file_path = os.path.join(
                DATA_PATH,
                action,
                str(sequence),
                f"{frame_num}.npy"
            )

            if not os.path.exists(file_path):
                valid_sequence = False
                break

            frame = np.load(file_path)

            if frame.shape != (FEATURES,):
                valid_sequence = False
                break

            if not np.all(np.isfinite(frame)):
                valid_sequence = False
                break

            # Reject frames with no detected hand
            if np.count_nonzero(frame) == 0:
                valid_sequence = False
                break

            window.append(frame)

        if valid_sequence and len(window) == SEQUENCE_LENGTH:

            sequences.append(window)
            labels.append(label_index)
            valid_count += 1

        else:
            skipped_count += 1

    print(
        f"{action}: {valid_count} valid sequences, "
        f"{skipped_count} skipped"
    )

# =====================================
# CONVERT TO NUMPY
# =====================================

X = np.asarray(sequences, dtype=np.float32)
y = np.asarray(labels, dtype=np.int32)

print("\nDataset shape:", X.shape)
print("Labels shape:", y.shape)

if len(X) == 0:
    raise ValueError("No valid sequences found!")

# Check that every class has enough samples
for index, action in enumerate(ACTIONS):
    count = np.sum(y == index)

    if count < 2:
        raise ValueError(
            f"Not enough valid sequences for {action}"
        )

# =====================================
# TRAIN / TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================
# BUILD MODEL
# =====================================

model = Sequential([
    tf.keras.Input(shape=(SEQUENCE_LENGTH, FEATURES)),

    LSTM(64, return_sequences=True, activation="tanh"),
    Dropout(0.3),

    LSTM(64, activation="tanh"),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dense(len(ACTIONS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# CALLBACKS
# =====================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# =====================================
# TRAIN MODEL
# =====================================

print("\nStarting training...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=150,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

# =====================================
# EVALUATE BEST MODEL
# =====================================

best_model = tf.keras.models.load_model(MODEL_PATH)

loss, accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n================================")
print("TRAINING COMPLETED")
print("================================")

print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# =====================================
# CLASS-WISE RESULTS
# =====================================

predictions = best_model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\nCLASS-WISE ACCURACY")

for index, action in enumerate(ACTIONS):

    mask = y_test == index
    total = np.sum(mask)

    correct = np.sum(predicted_labels[mask] == index)

    if total > 0:
        class_accuracy = correct / total * 100
        print(
            f"{action}: {class_accuracy:.2f}% "
            f"({correct}/{total})"
        )

print("\nNew model saved as:", MODEL_PATH)
