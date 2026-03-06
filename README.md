# 🖐️ Hand Gesture PC Controller

Control your computer with hand gestures detected live from your webcam.  
Uses **MediaPipe** for hand tracking, **scikit-learn** for ML classification,
and **pyautogui** to trigger real OS actions.

---

## 🗂️ Project Structure

```
gesture_pc_controller/
│
├── collect_data.py            # Step 1 – record your own gesture samples
├── generate_synthetic_data.py # (optional) bootstrap dataset without webcam
├── train_model.py             # Step 2 – train & evaluate the ML classifier
├── gesture_controller.py      # Step 3 – real-time gesture → PC action
├── model.pkl                  # Trained pipeline (auto-generated)
├── requirements.txt
│
└── dataset/
    ├── open_palm.csv
    ├── fist.csv
    ├── thumbs_up.csv
    └── peace.csv
```

---

## 🤌 Gestures & Actions

| Gesture | MediaPipe pose | PC Action |
|---------|---------------|-----------|
| **Open Palm** | All 5 fingers extended | ⏯ Play / Pause |
| **Fist** | All fingers curled | 🔉 Volume Down |
| **Thumbs Up** | Thumb up, others curled | 🔊 Volume Up |
| **Peace / V-sign** | Index + middle extended | ➡️ Next Slide / Right Arrow |

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

> **Windows users:** `pyautogui` volume keys work natively.  
> **macOS users:** grant Terminal/Python `Accessibility` permission in System Settings.  
> **Linux users:** install `python3-xlib` and/or `xdotool` if needed.

---

## 🚀 Quick Start (pre-trained model included)

A trained `model.pkl` is bundled with the project (trained on synthetic data).
You can skip straight to the controller:

```bash
python gesture_controller.py
```

For best accuracy on **your own hand**, collect real samples (Step 1 & 2 below).

---

## 📋 Step-by-Step: Full Pipeline

### Step 1 — Collect Gesture Data

```bash
python collect_data.py
```

| Key | Action |
|-----|--------|
| `1` | Select **open_palm** |
| `2` | Select **fist** |
| `3` | Select **thumbs_up** |
| `4` | Select **peace** |
| `s` | Toggle recording ON / OFF |
| `q` | Quit |

- Aim for **≥ 200 samples per gesture**
- Vary your hand angle, distance, and lighting for robustness
- The HUD shows live sample counts for each gesture

### Step 2 — Train the Model

```bash
python train_model.py
```

The script will:
1. Load all CSVs from `dataset/`
2. Apply mild data augmentation (Gaussian jitter) to the training set
3. Run **5-fold cross-validation** on four classifiers:
   - RandomForestClassifier ✅ (usually best)
   - KNeighborsClassifier
   - SVM (RBF kernel)
   - GradientBoostingClassifier
4. Pick the best model automatically
5. Evaluate on a held-out 20% test set
6. Save the pipeline as `model.pkl`

Expected output (with real webcam data):
```
Best model: RandomForest  (CV acc = 0.9870)
Test accuracy: 98.50%
Model saved → model.pkl
```

### Step 3 — Run the Gesture Controller

```bash
python gesture_controller.py
```

| Key | Action |
|-----|--------|
| `p` | Pause / resume gesture actions |
| `h` | Toggle hand skeleton overlay |
| `q` | Quit |

The window shows:
- Detected gesture + confidence bar
- Active PC action
- Action log (last 5 triggers)
- FPS counter

---

## 🧠 ML Pipeline Details

```
Webcam frame
    ↓
MediaPipe Hands (21 landmarks × {x, y})
    ↓
Feature engineering
    • translate to wrist-origin  (translation-invariant)
    • scale by bounding-box diagonal  (scale-invariant)
    → 42-element float32 vector
    ↓
Data augmentation (training only)
    • Gaussian noise  σ=0.005
    • Random scale  [0.85, 1.15]
    • Random rotation  [-15°, +15°]
    ↓
StandardScaler → RandomForestClassifier (300 trees)
    ↓
Temporal smoothing (majority-vote over last 12 frames)
    ↓
Confidence threshold (≥ 60%) + per-gesture cooldown
    ↓
pyautogui action
```

---

## 🔧 Customising Gestures

**Add a new gesture:**

1. Open `collect_data.py` → add an entry to `GESTURE_MAP`
2. Open `gesture_controller.py` → add an entry to `GESTURE_ACTIONS`
3. Re-run Steps 1 & 2

**Change an action:** edit the `GESTURE_ACTIONS` dict in `gesture_controller.py`.  
Any `pyautogui` call works — hotkeys, mouse clicks, typing, scrolling, etc.

---

## 🐛 Troubleshooting

| Problem | Fix |
|---------|-----|
| Webcam not found | Change `cv2.VideoCapture(0)` to `(1)` or `(2)` |
| Low accuracy | Collect more/varied real samples and retrain |
| Actions not firing | Check OS accessibility/automation permissions |
| MediaPipe install fails | Try `pip install mediapipe==0.10.14` |
| `model.pkl` not found | Run `python train_model.py` first |

---

## 📦 Dependencies

```
opencv-python   >= 4.8
mediapipe       >= 0.10
scikit-learn    >= 1.3
pandas          >= 2.0
numpy           >= 1.24
pyautogui       >= 0.9.54
joblib          >= 1.3
```
