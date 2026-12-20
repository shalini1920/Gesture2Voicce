
import os
import numpy as np

DATA_PATH = "Dataset_New"

actions = [
    "hello", "thank_you", "yes", "no", "name",
    "smile", "not_understood", "great", "help", "happy"
]

for action in actions:
    print(f"\n--- {action.upper()} ---")

    for sequence in range(30):
        folder = os.path.join(DATA_PATH, action, str(sequence))
        valid_frames = 0

        for frame_num in range(20):
            path = os.path.join(folder, f"{frame_num}.npy")

            if os.path.exists(path):
                try:
                    data = np.load(path)
                    if data.shape == (126,) and np.isfinite(data).all() and np.count_nonzero(data) > 0:
                        valid_frames += 1
                except Exception:
                    pass

        if valid_frames != 20:
            print(f"Sequence {sequence}: {valid_frames}/20 valid frames")
