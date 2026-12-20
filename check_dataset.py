
import os
import numpy as np

DATA_PATH = "dataset"

for action in os.listdir(DATA_PATH):
    action_path = os.path.join(DATA_PATH, action)

    if not os.path.isdir(action_path):
        continue

    valid = 0
    invalid = 0
    empty = 0
    shapes = {}

    for sequence in os.listdir(action_path):
        sequence_path = os.path.join(action_path, sequence)

        if not os.path.isdir(sequence_path):
            continue

        for file in os.listdir(sequence_path):
            if not file.endswith(".npy"):
                continue

            path = os.path.join(sequence_path, file)
            data = np.load(path)

            shapes[str(data.shape)] = shapes.get(str(data.shape), 0) + 1

            if data.shape == (126,):
                if np.count_nonzero(data) == 0:
                    empty += 1
                else:
                    valid += 1
            else:
                invalid += 1

    print(f"\nGESTURE: {action}")
    print("Valid frames:", valid)
    print("Empty frames:", empty)
    print("Invalid frames:", invalid)
    print("Shapes:", shapes)
