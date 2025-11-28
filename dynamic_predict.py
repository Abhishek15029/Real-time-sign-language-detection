import cv2
import numpy as np
import tensorflow as tf
import pyttsx3
import json

SEQUENCE_LEN = 30
IMG_SIZE = 64

# -------------------------
# LOAD MODEL
# -------------------------
model = tf.keras.models.load_model("dynamic_model.h5")

# -------------------------
# LOAD LABEL MAP
# -------------------------
with open("dynamic_label_map.json", "r", encoding="utf-8") as f:
    index_to_label_raw = json.load(f)
index_to_label = {int(k): v for k, v in index_to_label_raw.items()}

# -------------------------
# TEXT-TO-SPEECH ENGINE
# -------------------------
engine = pyttsx3.init()

cap = cv2.VideoCapture(0)
frames = []
last_spoken = None
speak_enabled = False  # voice OFF by default

print("Press 's' to toggle voice ON/OFF, 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 💡 Selfie-style mirror always ON
    frame = cv2.flip(frame, 1)
    display = frame.copy()

    # prepare frame for model
    small = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frames.append(small / 255.0)

    if len(frames) == SEQUENCE_LEN:
        seq = np.array(frames).reshape(1, SEQUENCE_LEN, IMG_SIZE, IMG_SIZE, 3)
        preds = model.predict(seq, verbose=0)
        idx = int(np.argmax(preds))
        label = index_to_label.get(idx, str(idx))

        cv2.putText(display, f"Predicted: {label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 🔊 Speak only if voice enabled AND label changed
        if speak_enabled and label != last_spoken:
            engine.say(label)
            engine.runAndWait()
            last_spoken = label

        frames = []  # reset sequence

    # show voice status on screen
    voice_status = "Voice: ON (press 's' to toggle)" if speak_enabled else "Voice: OFF (press 's' to toggle)"
    cv2.putText(display, voice_status, (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Dynamic Sign Prediction (press 'q' to quit)", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        speak_enabled = not speak_enabled
        print("Voice enabled:", speak_enabled)

cap.release()
cv2.destroyAllWindows()
