import os
import json
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models

BASE_PATH = r"D:\Mtech project\Real-Time-Sign-Language-Detection-Complete-Machine-Learning-Project-Tutorial-main\Dynamic data"
SENTENCE_PATH = os.path.join(BASE_PATH, "Frames_Sentence_Level")
WORD_PATH = os.path.join(BASE_PATH, "Frames_Word_Level")

SEQUENCE_LEN = 30
IMG_SIZE = 64

# -------------------------
# COLLECT ALL SAMPLES
# -------------------------
# Each sample = (sign_name, sample_folder_path)
samples = []

# Sentence-level: SIGN / 1 / images
if os.path.exists(SENTENCE_PATH):
    for sign_name in sorted(os.listdir(SENTENCE_PATH)):
        sign_folder = os.path.join(SENTENCE_PATH, sign_name)
        if not os.path.isdir(sign_folder):
            continue
        for sub in sorted(os.listdir(sign_folder)):
            sample_path = os.path.join(sign_folder, sub)
            if os.path.isdir(sample_path):
                samples.append((sign_name, sample_path))

# Word-level: SIGN / images directly
if os.path.exists(WORD_PATH):
    for sign_name in sorted(os.listdir(WORD_PATH)):
        sign_folder = os.path.join(WORD_PATH, sign_name)
        if not os.path.isdir(sign_folder):
            continue
        samples.append((sign_name, sign_folder))

if not samples:
    raise RuntimeError("No samples found in Frames_Sentence_Level or Frames_Word_Level.")

# Unique sign names
sign_names = sorted(list(set([s[0] for s in samples])))
label_to_index = {name: idx for idx, name in enumerate(sign_names)}
index_to_label = {idx: name for name, idx in label_to_index.items()}

print("Found sign classes:")
for idx, name in index_to_label.items():
    print(f"  {idx}: {name}")


def load_sample(sample_folder):
    """Load up to SEQUENCE_LEN frames from a folder of images."""
    frame_files = [f for f in os.listdir(sample_folder)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    frame_files = sorted(frame_files)

    if len(frame_files) == 0:
        return np.array([])

    # take up to SEQUENCE_LEN frames
    frame_files = frame_files[:SEQUENCE_LEN]

    seq = []
    for f in frame_files:
        img_path = os.path.join(sample_folder, f)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        seq.append(img)

    if len(seq) == 0:
        return np.array([])

    # pad if less than SEQUENCE_LEN
    if len(seq) < SEQUENCE_LEN:
        last = seq[-1]
        while len(seq) < SEQUENCE_LEN:
            seq.append(last)

    return np.array(seq)


# -------------------------
# BUILD DATASET
# -------------------------
X, y = [], []

for sign_name, sample_folder in samples:
    label_idx = label_to_index[sign_name]
    sequence = load_sample(sample_folder)
    if sequence.shape == () or len(sequence) == 0:
        # empty or invalid sample, skip
        continue
    if len(sequence) == SEQUENCE_LEN:
        X.append(sequence)
        y.append(label_idx)

X = np.array(X)
y = np.array(y)

print("\nDataset loaded:")
print("  X shape:", X.shape)
print("  y shape:", y.shape)

if X.shape[0] == 0:
    raise RuntimeError("No valid sequences found. Check your frames; many folders may be empty.")

# -------------------------
# BUILD CNN + LSTM MODEL
# -------------------------
cnn = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
])

inputs = layers.Input(shape=(SEQUENCE_LEN, IMG_SIZE, IMG_SIZE, 3))
cnn_out = layers.TimeDistributed(cnn)(inputs)
lstm_out = layers.LSTM(128)(cnn_out)
outputs = layers.Dense(len(sign_names), activation="softmax")(lstm_out)

model = models.Model(inputs, outputs)
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

print("\nTraining model...")
model.fit(X, y, epochs=10, batch_size=4)

model.save("dynamic_model.h5")
print("\nModel saved as dynamic_model.h5")

# save index → label mapping
with open("dynamic_label_map.json", "w", encoding="utf-8") as f:
    json.dump(index_to_label, f, ensure_ascii=False, indent=2)

print("Label map saved as dynamic_label_map.json")
