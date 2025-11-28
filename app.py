from function import *        # imports actions, mediapipe helpers, DATA_PATH, etc.
from keras.models import load_model
import numpy as np
import cv2

# ---------- Try to load text-to-speech (optional) ----------
try:
    import pyttsx3
    engine = pyttsx3.init()
    tts_available = True
except ImportError:
    engine = None
    tts_available = False

speech_enabled = False  # default OFF, toggle with 's' key


def speak(text):
    """Speak text if TTS is available and enabled."""
    if tts_available and speech_enabled:
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("Speech error:", e)


# ---------- Small helper for lighting correction ----------
def correct_lighting(bgr_roi):
    """
    Simple lighting correction using CLAHE on the V channel of HSV.
    This helps keep brightness more consistent, making Mediapipe + model more robust.
    """
    if bgr_roi is None or bgr_roi.size == 0:
        return bgr_roi

    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_eq = clahe.apply(v)

    hsv_eq = cv2.merge((h, s, v_eq))
    corrected = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
    return corrected


# ---------- Load trained model from model.h5 ----------
model = load_model("model.h5")
print("Model loaded from model.h5")

print("Classes (actions) from function.py:", actions)

# Decide if model is CNN (image) or LSTM (sequence)
input_shape = model.input_shape
print("Model input shape:", input_shape)

if len(input_shape) == 4:
    # (None, H, W, C)  -> CNN on images
    MODE = "cnn"
    MODE_TEXT = "Mode: CNN (image)"
    target_h, target_w = input_shape[1], input_shape[2]
    print("Running in CNN mode. Expecting images of size:", target_h, "x", target_w)

elif len(input_shape) == 3:
    # (None, T, F) -> sequence model (LSTM on Mediapipe keypoints)
    MODE = "lstm"
    seq_len, feat_dim = input_shape[1], input_shape[2]
    MODE_TEXT = "Mode: LSTM (Mediapipe 21 pts)"
    print("Running in LSTM mode. Expecting sequences of length:", seq_len, "features:", feat_dim)
    if feat_dim != 21 * 3:
        print("⚠ WARNING: LSTM feature dimension is", feat_dim,
              "but Mediapipe hand has 21*3 = 63. Make sure your training matched this.")
else:
    # Fallback – assume LSTM-style with 30×63
    MODE = "lstm"
    MODE_TEXT = "Mode: LSTM (default 30x63)"
    seq_len, feat_dim = 30, 63
    print("Unknown input shape, defaulting to LSTM mode with seq_len=30, feat_dim=63.")


# ---------- Common variables ----------
sequence = []        # used only in LSTM mode
sentence = []
accuracy = []
threshold = 0.7      # slightly higher threshold to avoid low-confidence random outputs
last_action = None

# ---------- Webcam ----------
cap = cv2.VideoCapture(0)

if MODE == "cnn":
    # ---------------------- CNN MODE ----------------------
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # If you want mirror view here, keep this; if not, comment it out.
        frame = cv2.flip(frame, 1)

        # ROI where hand should be
        roi = frame[40:400, 0:300]
        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)

        # Lighting correction on ROI before giving to CNN
        roi_corrected = correct_lighting(roi)

        # Show raw & corrected ROI like in data.py
        cv2.imshow("ROI raw", roi)
        cv2.imshow("ROI corrected", roi_corrected)

        try:
            resized = cv2.resize(roi_corrected, (target_w, target_h))
            img = resized.astype("float32") / 255.0
            img_batch = np.expand_dims(img, axis=0)

            # Predict
            res = model.predict(img_batch, verbose=0)[0]
            max_prob = float(np.max(res))
            max_index = int(np.argmax(res))
            predicted_action = actions[max_index] if max_index < len(actions) else str(max_index)

            if max_prob > threshold:
                current_acc = str(round(max_prob * 100, 2))
                if predicted_action != last_action:
                    sentence = [predicted_action]
                    accuracy = [current_acc]
                    last_action = predicted_action
                    speak(predicted_action)

        except Exception as e:
            print("Prediction error (CNN):", e)

        # ---------------- TOP DARK BAR UI ----------------
        cv2.rectangle(frame, (0, 0), (640, 40), (0, 0, 0), -1)

        # Mode text on top-right
        cv2.putText(
            frame,
            MODE_TEXT,
            (320, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        out_text = "Output: " + (" ".join(sentence) if sentence else "-")
        acc_text = ("  Acc: " + accuracy[-1] + "%") if accuracy else ""

        cv2.putText(frame, out_text + acc_text, (5, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Speech UI
        speech_status = "Speech: "
        if tts_available:
            speech_status += "ON" if speech_enabled else "OFF"
            speech_status += " (press 's')"
        else:
            speech_status += "Not installed"

        cv2.putText(frame, speech_status, (320, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("OpenCV Feed", frame)

        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s") and tts_available:
            speech_enabled = not speech_enabled

else:
    # ---------------------- LSTM MODE (Mediapipe keypoints) ----------------------
    with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # If you want mirror or not, decide here:
            frame = cv2.flip(frame, 1)

            roi = frame[40:400, 0:300]
            cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)

            # Lighting correction on ROI before Mediapipe
            roi_corrected = correct_lighting(roi)

            # Show raw & corrected ROI like in data.py
            cv2.imshow("ROI raw", roi)
            cv2.imshow("ROI corrected", roi_corrected)

            # Mediapipe run on corrected ROI → 21 points
            image, results = mediapipe_detection(roi_corrected, hands)

            # Check if a hand is present
            hand_detected = results.multi_hand_landmarks is not None

            if not hand_detected:
                # No hand: clear sequence & prediction state so we don't get random signs
                sequence = []
                last_action = None
                sentence = []
                accuracy = []
            else:
                # Hand detected: extract keypoints and update sequence
                keypoints = extract_keypoints(results)  # shape: (63,) for 21*3
                sequence.append(keypoints)
                sequence = sequence[-seq_len:]  # keep last seq_len frames

                try:
                    if len(sequence) == seq_len:
                        res = model.predict(
                            np.expand_dims(sequence, axis=0), verbose=0
                        )[0]

                        max_prob = float(np.max(res))
                        max_index = int(np.argmax(res))
                        predicted_action = actions[max_index] if max_index < len(actions) else str(max_index)

                        if max_prob > threshold:
                            current_acc = str(round(max_prob * 100, 2))
                            if predicted_action != last_action:
                                sentence = [predicted_action]
                                accuracy = [current_acc]
                                last_action = predicted_action
                                speak(predicted_action)
                except Exception as e:
                    print("Prediction error (LSTM):", e)

            # ---------------- TOP DARK BAR UI ----------------
            cv2.rectangle(frame, (0, 0), (640, 40), (0, 0, 0), -1)

            # Mode text on top-right
            cv2.putText(
                frame,
                MODE_TEXT,
                (320, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            if not hand_detected:
                out_text = "Output: No hand detected"
                acc_text = ""
            else:
                out_text = "Output: " + (" ".join(sentence) if sentence else "-")
                acc_text = ("  Acc: " + accuracy[-1] + "%") if accuracy else ""

            cv2.putText(
                frame,
                out_text + acc_text,
                (5, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Speech status
            speech_status = "Speech: "
            if tts_available:
                speech_status += "ON" if speech_enabled else "OFF"
                speech_status += " (press 's')"
            else:
                speech_status += "Not installed"

            cv2.putText(
                frame,
                speech_status,
                (320, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("OpenCV Feed", frame)

            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s") and tts_available:
                speech_enabled = not speech_enabled


# Cleanup
cap.release()
cv2.destroyAllWindows()
