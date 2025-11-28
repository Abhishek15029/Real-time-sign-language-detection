import cv2
import os
import time

BASE_PATH = r"D:\Mtech project\Real-Time-Sign-Language-Detection-Complete-Machine-Learning-Project-Tutorial-main\Dynamic data"

WORD_DIR = os.path.join(BASE_PATH, "Frames_Word_Level")
SENTENCE_DIR = os.path.join(BASE_PATH, "Frames_Sentence_Level")

os.makedirs(WORD_DIR, exist_ok=True)
os.makedirs(SENTENCE_DIR, exist_ok=True)

CAMERA_INDEX = 0  # use the index that worked in test_cam

# ---------- OPEN CAMERA ONCE ----------
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"❌ Could not open camera at index {CAMERA_INDEX}")
    raise SystemExit

# Optional: set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

ok, test_frame = cap.read()
if not ok or test_frame is None:
    print("❌ Camera opened but not returning frames.")
    cap.release()
    raise SystemExit

print(f"✅ Camera {CAMERA_INDEX} working, frame size: {test_frame.shape}")

mirror = True  # selfie view ON

print("\n======== Dynamic Sign Capture Tool ========")
print("Type sign name and press Enter.")
print("Type 'q' and press Enter to quit program.\n")

while True:
    # -------- ASK FOR SIGN NAME --------
    sign_name = input("Enter dynamic sign name (or 'q' to quit): ").strip()
    if sign_name.lower() == 'q':
        print("Exiting capture tool.")
        break

    if not sign_name:
        print("Sign name cannot be empty.")
        continue

    # Decide word vs sentence
    if " " in sign_name.strip():
        SAVE_DIR = SENTENCE_DIR
        print("\n📌 Detected multi-word sign → saving to Frames_Sentence_Level")
    else:
        SAVE_DIR = WORD_DIR
        print("\n📌 Detected single word → saving to Frames_Word_Level")

    folder_name = sign_name.replace(" ", "_")
    sign_dir = os.path.join(SAVE_DIR, folder_name)
    os.makedirs(sign_dir, exist_ok=True)

    # Continue numbering
    existing = [f for f in os.listdir(sign_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    start_idx = len(existing)

    print(f"📁 Saving frames to: {sign_dir}")
    print("Mirror: ON by default")
    print("Press 'm' to toggle mirror, 's' to start (3 sec timer), 'q' in window to quit ALL\n")

    quit_all = False

    # --------- WAIT FOR 's' FOR THIS SIGN --------
    while True:
        ok, raw_frame = cap.read()
        if not ok or raw_frame is None:
            cv2.waitKey(10)
            continue

        if mirror:
            raw_frame = cv2.flip(raw_frame, 1)

        preview_frame = raw_frame.copy()
        status = f"'s' start | 'm' mirror: {'ON' if mirror else 'OFF'} | 'q' quit all"
        cv2.putText(preview_frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Capture Dynamic Sign", preview_frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('m'), ord('M')):
            mirror = not mirror

        elif key == ord('s'):
            # ---- 3 SEC COUNTDOWN ----
            for t in range(3, 0, -1):
                ok, raw_frame = cap.read()
                if not ok or raw_frame is None:
                    cv2.waitKey(10)
                    continue
                if mirror:
                    raw_frame = cv2.flip(raw_frame, 1)

                preview_frame = raw_frame.copy()
                cv2.putText(preview_frame, f"Starting in {t}...",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 3)
                cv2.imshow("Capture Dynamic Sign", preview_frame)
                cv2.waitKey(1000)
            break  # go to capture loop

        elif key == ord('q'):
            quit_all = True
            break

    if quit_all:
        break

    # --------- CAPTURE 60 FRAMES FOR THIS SIGN (SMOOTH) --------
    TOTAL_FRAMES = 60
    frame_count = 0

    SAVE_INTERVAL = 0.08  # seconds between saved frames (~5 sec total)
    last_save_time = time.time()

    print(f"📸 Capturing {TOTAL_FRAMES} frames for sign '{sign_name}'...")

    while frame_count < TOTAL_FRAMES:
        ok, raw_frame = cap.read()
        if not ok or raw_frame is None:
            cv2.waitKey(10)
            continue

        if mirror:
            raw_frame = cv2.flip(raw_frame, 1)

        # ----- PREVIEW FRAME WITH TEXT (NOT SAVED) -----
        preview_frame = raw_frame.copy()
        cv2.putText(preview_frame,
                    f"{sign_name} | {frame_count+1}/{TOTAL_FRAMES} | Mirror: {'ON' if mirror else 'OFF'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 0, 0), 2)
        cv2.imshow("Capture Dynamic Sign", preview_frame)

        # ----- SAVE ONLY AT FIXED TIME INTERVAL -----
        now = time.time()
        if now - last_save_time >= SAVE_INTERVAL:
            save_frame = cv2.resize(raw_frame, (224, 224))
            idx = start_idx + frame_count
            frame_file = os.path.join(sign_dir, f"{idx:04d}.jpg")
            cv2.imwrite(frame_file, save_frame)
            frame_count += 1
            last_save_time = now

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Stopped by user (q in window).")
            quit_all = True
            break

    print(f"\n✅ Captured {frame_count} frames for sign '{sign_name}'")
    print(f"📁 Stored in: {sign_dir}\n")

    if quit_all:
        break

# ---------- CLEANUP ----------
cap.release()
cv2.destroyAllWindows()
print("👋 Camera released and windows closed.")
