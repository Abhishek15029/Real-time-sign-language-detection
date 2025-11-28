from function import *  # Import custom helper functions and global settings
from sklearn.model_selection import train_test_split  # To split data for training and testing
from keras.utils import to_categorical  # For encoding labels
from keras.models import Sequential  # Sequential model architecture
from keras.layers import LSTM, Dense  # Layers for the model
from keras.callbacks import TensorBoard, EarlyStopping  # For logging and smart stopping
import numpy as np
import os

# ---------------- CHECK CLASSES ----------------
if actions.size == 0:
    print("No classes found in 'Image/'. Please capture data with data.py first.")
    raise SystemExit

print("Training on classes:", actions)

# Map actions to numeric labels
label_map = {label: num for num, label in enumerate(actions)}

# ---------------- LOAD SEQUENCES ----------------
sequences, labels = [], []
for action in actions:
    action_dir = os.path.join(DATA_PATH, action)
    if not os.path.isdir(action_dir):
        print(
            f"[WARN] No keypoint folder found for action '{action}' in MP_Data/. Run collectdata.py first."
        )
        continue

    for sequence in os.listdir(action_dir):
        seq_dir = os.path.join(action_dir, sequence)
        if not os.path.isdir(seq_dir):
            continue

        window = []
        for frame_num in range(sequence_length):
            npy_path = os.path.join(seq_dir, f"{frame_num}.npy")
            if os.path.exists(npy_path):
                res = np.load(npy_path, allow_pickle=True)  # Load frame keypoints
            else:
                res = np.zeros(21 * 3)  # Pad missing frames with zero keypoints
            window.append(res)

        sequences.append(window)
        labels.append(label_map[action])

if not sequences:
    print("No training data found in MP_Data/. Please run collectdata.py first.")
    raise SystemExit

# ---------------- PREPARE DATA ----------------
X = np.array(sequences)  # Input data: (num_samples, sequence_length, 63)
y = to_categorical(labels).astype(int)  # Labels in categorical format

num_samples = len(sequences)
print(f"Total sequences found: {num_samples}")

# Choose max_epochs based on how much data you have
if num_samples < 500:
    max_epochs = 80
elif num_samples < 2000:
    max_epochs = 60
else:
    max_epochs = 40

print(f"Using max_epochs = {max_epochs} based on dataset size.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.05, stratify=y
)

log_dir = os.path.join("Logs")  # Log directory for TensorBoard
tb_callback = TensorBoard(log_dir=log_dir)  # Initialize TensorBoard callback

# EarlyStopping: stop when validation loss stops improving
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,             # wait 10 epochs with no improvement
    restore_best_weights=True,
    verbose=1,
)

# ---------------- DEFINE MODEL ----------------
model = Sequential(
    [
        LSTM(
            64,
            return_sequences=True,
            activation="relu",
            input_shape=(sequence_length, 21 * 3),
        ),  # First LSTM layer
        LSTM(128, return_sequences=True, activation="relu"),  # Second LSTM layer
        LSTM(64, return_sequences=False, activation="relu"),  # Third LSTM layer
        Dense(64, activation="relu"),  # Fully connected layer with 64 units
        Dense(32, activation="relu"),  # Fully connected layer with 32 units
        Dense(len(actions), activation="softmax"),  # Output layer
    ]
)

# Compile the model with optimizer, loss function, and evaluation metric
model.compile(
    optimizer="Adam",
    loss="categorical_crossentropy",
    metrics=["categorical_accuracy"],
)

# ---------------- TRAIN MODEL ----------------
history = model.fit(
    X_train,
    y_train,
    epochs=max_epochs,                 # dynamic, based on dataset size
    callbacks=[tb_callback, early_stop],
    validation_data=(X_test, y_test),
)

model.summary()  # Print the model architecture summary

# ---------------- SAVE MODEL ----------------
# Save the model architecture and weights
model_json = model.to_json()  # Serialize model to JSON
with open("model.json", "w") as json_file:
    json_file.write(model_json)

model.save("model.h5")  # Save model weights + architecture
print("Model saved successfully as model.h5 and model.json.")
