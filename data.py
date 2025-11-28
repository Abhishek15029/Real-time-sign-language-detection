import os
import time
import cv2

# Use Mediapipe utilities from your project
from function import mp_hands, mediapipe_detection, draw_styled_landmarks

# Directory where images for each sign are saved
BASE_DIR = "Image"
os.makedirs(BASE_DIR, exist_ok=True)

# Start video capture from the default camera (0 represents the first camera device)
cap = cv2.VideoCapture(0)

print("Webcam opened. We capture signs inside the white box (ROI).")
print("I will ask you sign name and number of images in the terminal.")
print("Type 'q' as sign name when you are completely done.\n")


# ------------ Helper functions ------------

def correct_lighting(bgr_roi):
    """
    Simple automatic lighting correction using CLAHE on V channel.
    This makes brightness more consistent.
    """
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_eq = clahe.apply(v)

    hsv_eq = cv2.merge((h, s, v_eq))
    corrected = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
    return corrected


def is_blurry(bgr_roi, thresh=70.0):
    """
    Check if ROI is too blurry.
    Uses variance of Laplacian: lower value = more blur.
    """
    gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < thresh, fm


# ------------ Main loop ------------

while True:
    # NOTE: only small 'q' quits; 'Q' is allowed as a SIGN name
    sign_name = input("Enter sign name (or 'q' to quit): ").strip()
    if not sign_name:
        continue
    if sign_name == "q":   # <-- changed from .lower() to exact 'q'
        break

    folder_name = sign_name.strip()
    sign_dir = os.path.join(BASE_DIR, folder_name)
    os.makedirs(sign_dir, exist_ok=True)

    existing = [f for f in os.listdir(sign_dir) if f.lower().endswith(".png")]
    start_idx = len(existing)

    try:
        num_images = int(input(f"How many images to capture for '{sign_name}'? "))
    except ValueError:
        num_images = 100
        print("Invalid number, defaulting to 100 images.")

    print(f"\nShow the sign '{sign_name}' in the ROI.")
    print("First, camera window will open.")
    print("Press 's' in the window to start, then 3-second timer will run.\n")

    # -------- WAIT FOR 's' TO START (live camera, no timer yet) --------
    print("Waiting for you to press 's' in the camera window...")
    wait_start = True
    while wait_start:
        ret, frame = cap.read()
        if not ret:
            continue

        # FORCE UN-MIRROR (your laptop feed is mirrored by hardware)
        frame = cv2.flip(frame, 1)

        # Draw ROI box
        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
        roi_preview = frame[40:400, 0:300]

        cv2.putText(
            frame,
            f"Sign: {sign_name} | Press 's' to start",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("data", frame)
        cv2.imshow("ROI", roi_preview)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('s'):
            wait_start = False
        elif key == ord('q'):
            print("Cancelled capture for this sign.")
            wait_start = False
            num_images = 0  # skip capture

    if num_images == 0:
        continue  # go back to ask next sign

    # -------- 3-second countdown ON CAMERA WINDOW --------
    print("Starting 3-second countdown...")
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # FORCE UN-MIRROR
        frame = cv2.flip(frame, 1)

        # Draw ROI box
        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
        roi_preview = frame[40:400, 0:300]

        elapsed = time.time() - start_time
        remaining = int(3 - elapsed) + 1  # shows 3,2,1

        if remaining <= 0:
            # Show final frame once before capture
            cv2.imshow("data", frame)
            cv2.imshow("ROI", roi_preview)
            cv2.waitKey(50)
            break

        # HIGH-VISIBILITY COUNTDOWN TEXT
        cv2.putText(
            frame,
            f"Get ready: {remaining} sec",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),  # black outline
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Get ready: {remaining} sec",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),  # yellow fill
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("data", frame)
        cv2.imshow("ROI", roi_preview)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

    print("Capturing images... Press 'q' in the window to stop early for this sign.")

    # -------- Capture loop with lighting + hand check + blur check --------
    captured = 0

    with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while captured < num_images:
            ret, frame = cap.read()
            if not ret:
                break

            # FORCE UN-MIRROR
            frame = cv2.flip(frame, 1)

            # Draw ROI and cut it out
            cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
            roi = frame[40:400, 0:300]

            # Lighting correction
            roi_corrected = correct_lighting(roi)

            # Hand detection with Mediapipe on corrected ROI
            image_mp, results = mediapipe_detection(roi_corrected, hands)
            hand_detected = results.multi_hand_landmarks is not None

            # Blur check
            blurry, sharp_val = is_blurry(roi_corrected)

            status_text = f"Sign: {sign_name} | Img: {start_idx + captured}"
            if not hand_detected:
                status_text += " | NO HAND"
            elif blurry:
                status_text += " | BLURRY"
            else:
                status_text += " | SAVED"

            # Status text on main frame
            cv2.putText(
                frame,
                status_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Draw landmarks on ROI view if hand is detected
            if hand_detected:
                draw_styled_landmarks(image_mp, results)

            # Show windows
            cv2.imshow("data", frame)
            cv2.imshow("ROI", image_mp if hand_detected else roi_corrected)

            # Save only if hand is present AND not blurry
            if hand_detected and not blurry:
                img_path = os.path.join(sign_dir, f"{start_idx + captured}.png")
                cv2.imwrite(img_path, roi_corrected)
                captured += 1

            # Let user stop early for this sign
            if cv2.waitKey(10) & 0xFF == ord("q"):
                print("Stopping capture for this sign early.")
                break

    print(f"Captured {captured} GOOD images for sign '{sign_name}'.\n")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Done capturing all signs.")
