from function import *  # Import custom functions and global settings
import cv2
import os

# This script converts raw images in Image/<SIGN_NAME>/ into keypoint .npy files in MP_Data/
# One image = one "sequence". Each sequence has 'sequence_length' frames (same keypoints repeated).

if actions.size == 0:
    print("No sign folders found inside 'Image/'. Please run data.py first to capture images.")
    raise SystemExit

print("Detected sign classes:", actions)

with mp_hands.Hands(
    model_complexity=0,
    min_detection_confidence=0.3,  # Lower confidence for more hand captures
    min_tracking_confidence=0.3,
) as hands:
    for action in actions:
        image_dir = os.path.join(IMAGE_PATH, action)
        if not os.path.isdir(image_dir):
            continue

        image_files = sorted(
            [
                f
                for f in os.listdir(image_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
        )

        if not image_files:
            print(f"[WARN] No images found for sign '{action}' in {image_dir}")
            continue

        print(f"\nProcessing sign '{action}' with {len(image_files)} images...")

        for seq_idx, img_name in enumerate(image_files):
            img_path = os.path.join(image_dir, img_name)
            frame = cv2.imread(img_path)
            if frame is None:
                print(f"[WARN] Cannot read image: {img_path}")
                continue

            # Run hand detection on the frame
            image, results = mediapipe_detection(frame, hands)
            draw_styled_landmarks(image, results)  # Draw hand landmarks if detected

            # Display the collection status
            message = f"Collecting keypoints for {action} - sample {seq_idx}"
            cv2.putText(
                image,
                message,
                (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                20.6,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Keypoint Extraction (press q to stop)", image)

            # Extract keypoints (one vector)
            keypoints = extract_keypoints(results)

            # Create sequence folder
            seq_dir = os.path.join(DATA_PATH, action, str(seq_idx))
            os.makedirs(seq_dir, exist_ok=True)

            # Save the same keypoints 'sequence_length' times (fake video sequence)
            for frame_num in range(sequence_length):
                npy_path = os.path.join(seq_dir, f"{frame_num}.npy")
                np.save(npy_path, keypoints)

            if cv2.waitKey(10) & 0xFF == ord("q"):  # Press 'q' to exit early
                print("Stopped by user.")
                cv2.destroyAllWindows()
                raise SystemExit

    cv2.destroyAllWindows()
