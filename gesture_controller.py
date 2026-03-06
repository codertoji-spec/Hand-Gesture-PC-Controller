"""
gesture_controller.py
=====================
Hand Gesture PC Controller — Real-Time Inference & Action Trigger

Loads the trained model, opens the webcam, predicts the hand gesture
in every frame, and fires the matching computer action via pyautogui.

Run:
    python gesture_controller.py

Controls (while the window is open):
    q  →  quit
    p  →  pause / resume gesture actions (freeze mode)
    h  →  toggle landmark skeleton display
"""

import os
import sys
import time
import collections
import warnings
warnings.filterwarnings("ignore")

import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyautogui

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# ── Safety ─────────────────────────────────────────────────────────────────
pyautogui.FAILSAFE   = True     # move mouse to corner to abort
pyautogui.PAUSE      = 0.05     # slight delay between pyautogui calls


# ── Gesture → Action map ───────────────────────────────────────────────────
#
#   Each entry:
#       "gesture_label": {
#           "action"      : human-readable description
#           "cooldown_s"  : seconds before the same gesture fires again
#           "fn"          : callable that executes the PC action
#       }
#
def _volume_up():
    pyautogui.press("volumeup", presses=3)

def _volume_down():
    pyautogui.press("volumedown", presses=3)

def _play_pause():
    pyautogui.press("playpause")

def _next_slide():
    pyautogui.press("right")     # works in PowerPoint / Impress / browsers

GESTURE_ACTIONS = {
    "open_palm"  : {"action": "Play / Pause",      "cooldown_s": 1.5, "fn": _play_pause},
    "fist"       : {"action": "Volume Down",        "cooldown_s": 0.8, "fn": _volume_down},
    "thumbs_up"  : {"action": "Volume Up",          "cooldown_s": 0.8, "fn": _volume_up},
    "peace"      : {"action": "Next Slide / →",     "cooldown_s": 1.0, "fn": _next_slide},
}

# ── Colours (BGR) ──────────────────────────────────────────────────────────
COLOUR_BG       = (15, 15, 15)
COLOUR_GREEN    = (0, 230, 80)
COLOUR_RED      = (0, 50, 220)
COLOUR_YELLOW   = (0, 210, 255)
COLOUR_WHITE    = (235, 235, 235)
COLOUR_GREY     = (120, 120, 120)
COLOUR_CYAN     = (220, 210, 0)
COLOUR_ORANGE   = (0, 140, 255)


# ── Feature extraction (must match collect_data.py) ────────────────────────
def landmarks_to_features(hand_landmarks) -> list[float]:
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark],
                   dtype=np.float32)
    pts -= pts[0]                                    # translate to wrist origin
    bbox_diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
    if bbox_diag > 1e-6:
        pts /= bbox_diag                             # scale-normalise
    return pts.flatten().tolist()


# ── Smoothing buffer ───────────────────────────────────────────────────────
class GestureBuffer:
    """Majority-vote over the last N predictions for temporal smoothing."""

    def __init__(self, size: int = 10):
        self._buf = collections.deque(maxlen=size)

    def push(self, label: str):
        self._buf.append(label)

    def top(self) -> str | None:
        if not self._buf:
            return None
        return collections.Counter(self._buf).most_common(1)[0][0]

    def clear(self):
        self._buf.clear()


# ── Action logger ──────────────────────────────────────────────────────────
class ActionLog:
    """Keeps the last N action messages to display on screen."""

    def __init__(self, maxlen: int = 5):
        self._entries = collections.deque(maxlen=maxlen)

    def log(self, gesture: str, action: str):
        ts = time.strftime("%H:%M:%S")
        self._entries.appendleft(f"[{ts}]  {gesture:<12} → {action}")
        print(f"  Gesture detected: {gesture}")
        print(f"  Action          : {action}\n")

    def entries(self) -> list[str]:
        return list(self._entries)


# ── HUD drawing ────────────────────────────────────────────────────────────
def draw_hud(frame, gesture: str | None, confidence: float,
             paused: bool, hand_visible: bool,
             action_log: ActionLog, show_skeleton: bool):
    h, w = frame.shape[:2]

    # ── Top panel ──────────────────────────────────────────────────────
    panel_h = 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Gesture label
    if gesture:
        g_col = COLOUR_GREEN if not paused else COLOUR_GREY
        cv2.putText(frame, f"Gesture: {gesture.replace('_', ' ').upper()}",
                    (12, 36), cv2.FONT_HERSHEY_DUPLEX, 0.9, g_col, 2)
        action_txt = GESTURE_ACTIONS.get(gesture, {}).get("action", "")
        cv2.putText(frame, f"Action : {action_txt}",
                    (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOUR_YELLOW, 1)

        # Confidence bar
        bar_x, bar_y, bar_w, bar_h = w - 220, 16, 200, 22
        fill_w = int(bar_w * confidence)
        bar_col = COLOUR_GREEN if confidence >= 0.75 else COLOUR_ORANGE
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                      bar_col, -1)
        cv2.putText(frame, f"{confidence * 100:.0f}%",
                    (bar_x, bar_y + bar_h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOUR_WHITE, 1)
    else:
        cv2.putText(frame, "Gesture: — (no hand detected)" if not hand_visible
                    else "Gesture: — (detecting …)",
                    (12, 36), cv2.FONT_HERSHEY_DUPLEX, 0.9, COLOUR_GREY, 2)

    # Status badges
    y_badge = 95
    hand_col = COLOUR_GREEN if hand_visible else COLOUR_RED
    cv2.putText(frame, "● HAND" if hand_visible else "○ HAND",
                (12, y_badge), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hand_col, 1)

    pause_col = COLOUR_RED if paused else COLOUR_GREEN
    cv2.putText(frame, "■ PAUSED" if paused else "► ACTIVE",
                (90, y_badge), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pause_col, 1)

    skel_col = COLOUR_CYAN if show_skeleton else COLOUR_GREY
    cv2.putText(frame, "[h]skeleton" if show_skeleton else "[h]no skeleton",
                (175, y_badge), cv2.FONT_HERSHEY_SIMPLEX, 0.48, skel_col, 1)

    # ── Action log panel (bottom) ───────────────────────────────────────
    log_entries  = action_log.entries()
    log_panel_h  = max(1, len(log_entries)) * 24 + 30
    log_y_start  = h - log_panel_h
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, log_y_start), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay2, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "Action Log:", (10, log_y_start + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOUR_GREY, 1)
    for i, entry in enumerate(log_entries):
        alpha = max(0.3, 1.0 - i * 0.18)
        col   = tuple(int(c * alpha) for c in COLOUR_WHITE)
        cv2.putText(frame, entry,
                    (10, log_y_start + 42 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1)

    # ── Key hints ───────────────────────────────────────────────────────
    cv2.putText(frame, "[p] pause/resume   [h] skeleton   [q] quit",
                (10, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOUR_GREY, 1)


# ── Load model ─────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Model not found: {MODEL_PATH}")
        print("  Run  python train_model.py  first.\n")
        sys.exit(1)
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle["pipeline"]
    le       = bundle["label_encoder"]
    print(f"[INFO] Model loaded from {MODEL_PATH}")
    print(f"[INFO] Gesture classes : {list(le.classes_)}")
    return pipeline, le


# ── Main loop ──────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  HAND GESTURE PC CONTROLLER")
    print("=" * 55)

    pipeline, le = load_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check device index.")

    # Optionally set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_hands   = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles  = mp.solutions.drawing_styles

    gesture_buffer = GestureBuffer(size=12)
    action_log     = ActionLog(maxlen=5)

    # Per-gesture cooldown timers
    last_action_time = {g: 0.0 for g in GESTURE_ACTIONS}

    paused        = False
    show_skeleton = True
    CONFIDENCE_THRESHOLD = 0.60

    print("[INFO] Webcam open. Press 'q' to quit.\n")
    print("  Gesture          →  Action")
    print("  Open Palm        →  Play / Pause")
    print("  Fist             →  Volume Down")
    print("  Thumbs Up        →  Volume Up")
    print("  Peace            →  Next Slide / →")
    print()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        frame_count  = 0
        fps_timer    = time.time()
        current_fps  = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame.")
                continue

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            # FPS calculation
            frame_count += 1
            if frame_count % 30 == 0:
                current_fps = 30 / (time.time() - fps_timer)
                fps_timer   = time.time()

            # ── Hand detection ─────────────────────────────────────────
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            hand_visible = False
            predicted_gesture  = None
            predicted_conf     = 0.0

            if result.multi_hand_landmarks:
                hand_lm      = result.multi_hand_landmarks[0]
                hand_visible = True

                # Draw landmarks
                if show_skeleton:
                    mp_drawing.draw_landmarks(
                        frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                # ── Feature extraction & prediction ────────────────────
                features = landmarks_to_features(hand_lm)
                proba    = pipeline.predict_proba([features])[0]
                top_idx  = int(np.argmax(proba))
                top_conf = float(proba[top_idx])
                top_lbl  = le.classes_[top_idx]

                if top_conf >= CONFIDENCE_THRESHOLD:
                    gesture_buffer.push(top_lbl)
                else:
                    gesture_buffer.clear()

                smoothed = gesture_buffer.top()
                predicted_gesture = smoothed
                predicted_conf    = top_conf

                # ── Fire action ────────────────────────────────────────
                if smoothed and not paused:
                    info = GESTURE_ACTIONS.get(smoothed)
                    if info:
                        now      = time.time()
                        cooldown = info["cooldown_s"]
                        if now - last_action_time[smoothed] >= cooldown:
                            last_action_time[smoothed] = now
                            try:
                                info["fn"]()
                                action_log.log(smoothed, info["action"])
                            except Exception as e:
                                print(f"[WARN] Action failed: {e}")
            else:
                gesture_buffer.clear()

            # ── HUD ────────────────────────────────────────────────────
            draw_hud(frame, predicted_gesture, predicted_conf,
                     paused, hand_visible, action_log, show_skeleton)

            # FPS counter top-right
            cv2.putText(frame, f"FPS: {current_fps:.1f}",
                        (w - 110, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOUR_GREY, 1)

            cv2.imshow("Hand Gesture PC Controller", frame)

            # ── Key handling ───────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[INFO] Quit requested.")
                break
            elif key == ord("p"):
                paused = not paused
                print(f"[INFO] {'PAUSED' if paused else 'RESUMED'}")
            elif key == ord("h"):
                show_skeleton = not show_skeleton

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Controller stopped.\n")


if __name__ == "__main__":
    main()
