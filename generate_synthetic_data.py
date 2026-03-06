"""
generate_synthetic_data.py
==========================
Generates realistic synthetic hand-landmark data for all four gestures
so the model can be trained and shipped without requiring webcam collection.

Each gesture is defined by approximate MediaPipe landmark positions
derived from real hand poses, then perturbed with noise + augmentation
to simulate natural variation.

Run (optional – only needed to regenerate the dataset):
    python generate_synthetic_data.py
"""

import os
import numpy as np
import pandas as pd

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

N_SAMPLES   = 500   # samples per gesture
NOISE_STD   = 0.025 # landmark jitter

# ── Canonical landmark positions (wrist-centred, rough normalisation) ──────
# MediaPipe 21 landmarks: [wrist, thumb_cmc, thumb_mcp, thumb_ip, thumb_tip,
#  index_mcp, index_pip, index_dip, index_tip,
#  middle_mcp, middle_pip, middle_dip, middle_tip,
#  ring_mcp, ring_pip, ring_dip, ring_tip,
#  pinky_mcp, pinky_pip, pinky_dip, pinky_tip]

# All coords are (x, y) in wrist-relative, bounding-box-normalised space.
# x → horizontal (right=+), y → vertical (up=+, remember webcam flips y)

GESTURES = {

    # ── Open Palm: all fingers extended and spread ─────────────────────────
    "open_palm": np.array([
        [0.00,  0.00],   # 0  wrist
        [-0.15, 0.20],   # 1  thumb_cmc
        [-0.28, 0.40],   # 2  thumb_mcp
        [-0.42, 0.55],   # 3  thumb_ip
        [-0.55, 0.70],   # 4  thumb_tip
        [-0.10, 0.60],   # 5  index_mcp
        [-0.10, 0.80],   # 6  index_pip
        [-0.10, 0.95],   # 7  index_dip
        [-0.10, 1.10],   # 8  index_tip
        [ 0.03, 0.62],   # 9  middle_mcp
        [ 0.03, 0.83],   # 10 middle_pip
        [ 0.03, 0.98],   # 11 middle_dip
        [ 0.03, 1.14],   # 12 middle_tip
        [ 0.17, 0.60],   # 13 ring_mcp
        [ 0.17, 0.80],   # 14 ring_pip
        [ 0.17, 0.94],   # 15 ring_dip
        [ 0.17, 1.08],   # 16 ring_tip
        [ 0.30, 0.55],   # 17 pinky_mcp
        [ 0.30, 0.72],   # 18 pinky_pip
        [ 0.30, 0.85],   # 19 pinky_dip
        [ 0.30, 0.97],   # 20 pinky_tip
    ], dtype=np.float32),

    # ── Fist: all fingers curled ───────────────────────────────────────────
    "fist": np.array([
        [ 0.00,  0.00],  # 0  wrist
        [-0.10,  0.20],  # 1  thumb_cmc
        [-0.15,  0.35],  # 2  thumb_mcp
        [-0.15,  0.30],  # 3  thumb_ip   (folded over)
        [-0.12,  0.25],  # 4  thumb_tip
        [-0.12,  0.55],  # 5  index_mcp
        [-0.14,  0.60],  # 6  index_pip  (curled)
        [-0.13,  0.48],  # 7  index_dip
        [-0.10,  0.38],  # 8  index_tip
        [ 0.01,  0.58],  # 9  middle_mcp
        [-0.01,  0.62],  # 10 middle_pip
        [ 0.00,  0.50],  # 11 middle_dip
        [ 0.01,  0.40],  # 12 middle_tip
        [ 0.14,  0.56],  # 13 ring_mcp
        [ 0.13,  0.60],  # 14 ring_pip
        [ 0.13,  0.49],  # 15 ring_dip
        [ 0.12,  0.39],  # 16 ring_tip
        [ 0.27,  0.50],  # 17 pinky_mcp
        [ 0.26,  0.54],  # 18 pinky_pip
        [ 0.26,  0.44],  # 19 pinky_dip
        [ 0.25,  0.35],  # 20 pinky_tip
    ], dtype=np.float32),

    # ── Thumbs Up: thumb up, other fingers curled ─────────────────────────
    "thumbs_up": np.array([
        [ 0.00,  0.00],  # 0  wrist
        [-0.12,  0.22],  # 1  thumb_cmc
        [-0.25,  0.42],  # 2  thumb_mcp
        [-0.35,  0.60],  # 3  thumb_ip
        [-0.45,  0.80],  # 4  thumb_tip   ← pointing up
        [-0.08,  0.52],  # 5  index_mcp
        [-0.10,  0.55],  # 6  index_pip   (curled)
        [-0.09,  0.44],  # 7  index_dip
        [-0.07,  0.35],  # 8  index_tip
        [ 0.03,  0.54],  # 9  middle_mcp
        [ 0.02,  0.57],  # 10 middle_pip
        [ 0.02,  0.46],  # 11 middle_dip
        [ 0.02,  0.37],  # 12 middle_tip
        [ 0.15,  0.52],  # 13 ring_mcp
        [ 0.14,  0.55],  # 14 ring_pip
        [ 0.13,  0.44],  # 15 ring_dip
        [ 0.12,  0.36],  # 16 ring_tip
        [ 0.28,  0.47],  # 17 pinky_mcp
        [ 0.27,  0.50],  # 18 pinky_pip
        [ 0.26,  0.41],  # 19 pinky_dip
        [ 0.25,  0.33],  # 20 pinky_tip
    ], dtype=np.float32),

    # ── Peace / V-sign: index + middle up, rest curled ────────────────────
    "peace": np.array([
        [ 0.00,  0.00],  # 0  wrist
        [-0.12,  0.20],  # 1  thumb_cmc
        [-0.20,  0.30],  # 2  thumb_mcp
        [-0.22,  0.27],  # 3  thumb_ip   (curled alongside)
        [-0.20,  0.22],  # 4  thumb_tip
        [-0.13,  0.58],  # 5  index_mcp
        [-0.13,  0.78],  # 6  index_pip  ← extended
        [-0.13,  0.93],  # 7  index_dip
        [-0.13,  1.08],  # 8  index_tip
        [ 0.01,  0.60],  # 9  middle_mcp
        [ 0.01,  0.80],  # 10 middle_pip ← extended
        [ 0.01,  0.95],  # 11 middle_dip
        [ 0.01,  1.10],  # 12 middle_tip
        [ 0.15,  0.55],  # 13 ring_mcp
        [ 0.14,  0.58],  # 14 ring_pip   (curled)
        [ 0.13,  0.47],  # 15 ring_dip
        [ 0.12,  0.37],  # 16 ring_tip
        [ 0.28,  0.50],  # 17 pinky_mcp
        [ 0.27,  0.52],  # 18 pinky_pip  (curled)
        [ 0.26,  0.42],  # 19 pinky_dip
        [ 0.25,  0.33],  # 20 pinky_tip
    ], dtype=np.float32),
}


def normalise(pts: np.ndarray) -> np.ndarray:
    """Translate+scale exactly as collect_data.py does."""
    pts = pts - pts[0]
    diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
    if diag > 1e-6:
        pts /= diag
    return pts


def make_samples(canonical: np.ndarray, n: int, noise_std: float) -> np.ndarray:
    samples = []
    base = normalise(canonical.copy())
    for _ in range(n):
        # Additive noise
        jitter = np.random.normal(0, noise_std, base.shape).astype(np.float32)
        # Small random scale factor (0.85 – 1.15)
        scale  = np.random.uniform(0.85, 1.15)
        # Small random rotation (–15° to +15°)
        angle  = np.random.uniform(-15, 15) * np.pi / 180
        c, s   = np.cos(angle), np.sin(angle)
        R      = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts    = (base + jitter) * scale
        pts    = pts @ R.T
        pts    = normalise(pts)
        samples.append(pts.flatten())
    return np.array(samples, dtype=np.float32)


def build_col_names() -> list[str]:
    cols = []
    for i in range(1, 22):
        cols += [f"x{i}", f"y{i}"]
    cols.append("label")
    return cols


def main():
    cols = build_col_names()
    print("Generating synthetic hand-gesture dataset …\n")

    for gesture, canonical in GESTURES.items():
        samples = make_samples(canonical, N_SAMPLES, NOISE_STD)
        labels  = np.full((N_SAMPLES, 1), gesture, dtype=object)
        data    = np.hstack([samples, labels])
        df      = pd.DataFrame(data, columns=cols)
        path    = os.path.join(DATASET_DIR, f"{gesture}.csv")
        df.to_csv(path, index=False)
        print(f"  {gesture:15s}: {N_SAMPLES} samples  →  {path}")

    print(f"\nDone. CSVs saved in: {DATASET_DIR}")
    print("Run  python train_model.py  to train the model.\n")


if __name__ == "__main__":
    main()
