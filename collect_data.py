"""
collect_data.py
===============
Hand Gesture PC Controller — Data Collection Script

This script captures webcam frames, detects hand landmarks using MediaPipe,
and saves the 21 (x, y) landmark coordinates to per-gesture CSV files.

HOW TO USE
----------
Run:
    python collect_data.py

Controls (while the window is open):
    1  → record samples for "open_palm"
    2  → record samples for "fist"
    3  → record samples for "thumbs_up"
    4  → record samples for "peace"
    s  → toggle saving ON / OFF
    q  → quit

Aim for at least 200 samples per gesture for a good model.
"""

import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os
import time

# ── Paths ──────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

GESTURE_MAP = {
    "1": "open_palm",
    "2": "fist",
    "3": "thumbs_up",
    "4": "peace",
}

# ── MediaPipe setup ────────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

# ── Helper: extract flat feature vector from landmarks ─────────────────────
def landmarks_to_features(hand_landmarks):
    """
    Convert 21 MediaPipe hand landmarks to a 42-element flat list [x1,y1,...,x21,y21].
    Coordinates are normalised relative to the wrist (landmark 0) so the feature
    vector is translation-invariant, then scaled by the hand bounding-box so it
    is scale-invariant too.
    """
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32)

    # 1. Translate so wrist is at origin
    pts -= pts[0]

    # 2. Scale by bounding-box diagonal (avoid zero-division)
    bbox_diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
    if bbox_diag > 1e-6:
        pts /= bbox_diag

    return pts.flatten().tolist()   # 42 values


def get_csv_path(gesture_name: str) -> str:
    return os.path.join(DATASET_DIR, f"{gesture_name}.csv")


def append_sample(gesture_name: str, features: list):
    """Append one row to the gesture CSV, creating the file if needed."""
    csv_path = get_csv_path(gesture_name)
    cols = [f"x{i+1}" if j == 0 else f"y{i+1}"
            for i in range(21) for j in range(2)]
    row  = features + [gesture_name]

    if not os.path.exists(csv_path):
        df = pd.DataFrame([row], columns=cols + ["label"])
        df.to_csv(csv_path, index=False)
    else:
        with open(csv_path, "a") as f:
            f.write(",".join(map(str, row)) + "\n")


def count_samples(gesture_name: str) -> int:
    csv_path = get_csv_path(gesture_name)
    if not os.path.exists(csv_path):
        return 0
    try:
        return len(pd.read_csv(csv_path))
    except Exception:
        return 0


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check device index.")

    current_gesture = None   # which gesture we're recording
    saving          = False  # whether to actually save frames
    sample_delay    = 0.05   # seconds between saves (≈20 fps max)
    last_save_time  = 0.0

    print("\n" + "=" * 55)
    print("  HAND GESTURE DATA COLLECTOR")
    print("=" * 55)
    print("  Keys:")
    for key, name in GESTURE_MAP.items():
        print(f"    {key}  →  select gesture: {name}")
    print("    s  →  toggle save ON / OFF")
    print("    q  →  quit")
    print("=" * 55 + "\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to grab frame.")
                continue

            frame = cv2.flip(frame, 1)   # mirror for natural feel
            h, w  = frame.shape[:2]

            # ── Hand detection ─────────────────────────────────────────
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            hand_detected = False
            if result.multi_hand_landmarks:
                hand_lm = result.multi_hand_landmarks[0]

                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
                hand_detected = True

                # Save sample if enabled
                now = time.time()
                if saving and current_gesture and (now - last_save_time) >= sample_delay:
                    features = landmarks_to_features(hand_lm)
                    append_sample(current_gesture, features)
                    last_save_time = now

            # ── HUD overlay ────────────────────────────────────────────
            panel_h = 160
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            # Status text
            gesture_txt = current_gesture if current_gesture else "None selected"
            save_colour = (0, 255, 80) if saving else (0, 60, 220)
            save_txt    = "SAVING ●" if saving else "PAUSED  ○"

            cv2.putText(frame, f"Gesture : {gesture_txt}",
                        (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 0), 2)
            cv2.putText(frame, f"Record  : {save_txt}",
                        (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.75, save_colour, 2)

            hand_col = (0, 255, 0) if hand_detected else (0, 0, 255)
            hand_lbl = "Hand: DETECTED" if hand_detected else "Hand: NOT FOUND"
            cv2.putText(frame, hand_lbl,
                        (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hand_col, 2)

            # Sample counts
            counts_str = "  |  ".join(
                f"{name}: {count_samples(name)}"
                for name in GESTURE_MAP.values()
            )
            cv2.putText(frame, counts_str,
                        (12, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

            # Key hints at bottom
            hint = "[1]open_palm  [2]fist  [3]thumbs_up  [4]peace  [s]save  [q]quit"
            cv2.putText(frame, hint,
                        (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

            cv2.imshow("Gesture Data Collector", frame)

            # ── Key handling ───────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                saving = not saving
                print(f"[INFO] Saving {'ON' if saving else 'OFF'}"
                      f" — gesture: {current_gesture}")
            elif chr(key) in GESTURE_MAP:
                current_gesture = GESTURE_MAP[chr(key)]
                saving = False   # require explicit re-enable
                print(f"[INFO] Selected gesture: {current_gesture}")

    cap.release()
    cv2.destroyAllWindows()

    print("\n[INFO] Data collection complete. Sample counts:")
    for name in GESTURE_MAP.values():
        print(f"  {name:15s}: {count_samples(name)} samples")
    print(f"\n[INFO] CSV files saved in: {DATASET_DIR}")
    print("[NEXT] Run  python train_model.py  to train the classifier.\n")


if __name__ == "__main__":
    main()
