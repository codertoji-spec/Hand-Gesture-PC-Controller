"""
train_model.py
==============
Hand Gesture PC Controller — Model Training Script

Loads all gesture CSV files from the dataset/ directory, trains a
RandomForestClassifier (with an optional KNN for comparison), evaluates
accuracy with cross-validation and a held-out test set, and saves the
final pipeline as model.pkl.

Run:
    python train_model.py
"""

import os
import sys
import glob
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors         import KNeighborsClassifier
from sklearn.svm               import SVC
from sklearn.pipeline          import Pipeline
from sklearn.preprocessing     import StandardScaler, LabelEncoder
from sklearn.model_selection   import (train_test_split, cross_val_score,
                                       StratifiedKFold, GridSearchCV)
from sklearn.metrics           import (classification_report, confusion_matrix,
                                       accuracy_score)

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH  = os.path.join(BASE_DIR, "model.pkl")

GESTURE_LABELS = ["open_palm", "fist", "thumbs_up", "peace"]
MIN_SAMPLES    = 30   # minimum per gesture before training is attempted


# ── 1. Load dataset ────────────────────────────────────────────────────────
def load_dataset() -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """
    Read all gesture CSVs and return (X, y_encoded, label_encoder).
    Each row has 42 features (x1,y1,...,x21,y21) + 'label'.
    """
    frames = []
    print("\n[INFO] Loading dataset …")

    for gesture in GESTURE_LABELS:
        csv_path = os.path.join(DATASET_DIR, f"{gesture}.csv")
        if not os.path.exists(csv_path):
            print(f"  [WARN] Missing file: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        if len(df) < MIN_SAMPLES:
            print(f"  [WARN] {gesture}: only {len(df)} samples "
                  f"(need ≥ {MIN_SAMPLES}) — skipping")
            continue
        print(f"  {gesture:15s}: {len(df):5d} samples")
        frames.append(df)

    if not frames:
        print("\n[ERROR] No usable CSV files found in dataset/")
        print("  Run  python collect_data.py  first to collect gesture data.\n")
        sys.exit(1)

    data = pd.concat(frames, ignore_index=True)

    # Drop rows that have any NaN
    before = len(data)
    data.dropna(inplace=True)
    if len(data) < before:
        print(f"  [INFO] Dropped {before - len(data)} rows with NaN values.")

    feature_cols = [c for c in data.columns if c != "label"]
    X = data[feature_cols].values.astype(np.float32)
    y_raw = data["label"].values

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    print(f"\n  Total samples : {len(X)}")
    print(f"  Feature dims  : {X.shape[1]}")
    print(f"  Classes       : {list(le.classes_)}")
    return X, y, le


# ── 2. Data augmentation (mild jitter) ────────────────────────────────────
def augment(X: np.ndarray, y: np.ndarray,
            factor: int = 3, noise_std: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """
    Simple augmentation: add Gaussian noise to create extra synthetic samples.
    This improves generalisation when the dataset is small.
    """
    X_aug = [X]
    y_aug = [y]
    for _ in range(factor):
        noise = np.random.normal(0, noise_std, X.shape).astype(np.float32)
        X_aug.append(X + noise)
        y_aug.append(y)
    return np.vstack(X_aug), np.concatenate(y_aug)


# ── 3. Build candidate pipelines ──────────────────────────────────────────
def build_pipelines() -> dict[str, Pipeline]:
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                metric="euclidean",
            )),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=42,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=4,
                random_state=42,
            )),
        ]),
    }


# ── 4. Cross-validate all models, pick best ────────────────────────────────
def select_best_model(
    pipelines: dict[str, Pipeline],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[str, Pipeline]:

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name  = None
    best_score = -1.0
    best_pipe  = None

    print("\n[INFO] Cross-validation results (5-fold):")
    print(f"  {'Model':<22} {'Mean Acc':>9}  {'Std':>7}")
    print("  " + "-" * 42)

    for name, pipe in pipelines.items():
        scores = cross_val_score(pipe, X_train, y_train,
                                 cv=cv, scoring="accuracy", n_jobs=-1)
        mean, std = scores.mean(), scores.std()
        print(f"  {name:<22} {mean:>8.4f}   ±{std:.4f}")

        if mean > best_score:
            best_score = mean
            best_name  = name
            best_pipe  = pipe

    print(f"\n  ✔  Best model: {best_name}  (CV acc = {best_score:.4f})")
    return best_name, best_pipe


# ── 5. Evaluate on held-out test set ──────────────────────────────────────
def evaluate(model: Pipeline,
             X_test: np.ndarray,
             y_test: np.ndarray,
             le: LabelEncoder):

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print("\n[INFO] Test-set evaluation:")
    print(f"  Accuracy : {acc * 100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=le.classes_,
                                zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion Matrix (rows=true, cols=pred):")
    header = "        " + "  ".join(f"{c:>10}" for c in le.classes_)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>10}" for v in row)
        print(f"  {le.classes_[i]:>6}  {row_str}")

    return acc


# ── 6. Save model bundle ───────────────────────────────────────────────────
def save_model(model: Pipeline, le: LabelEncoder, path: str):
    bundle = {"pipeline": model, "label_encoder": le}
    joblib.dump(bundle, path)
    size_kb = os.path.getsize(path) / 1024
    print(f"\n[INFO] Model saved → {path}  ({size_kb:.1f} KB)")


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  HAND GESTURE CLASSIFIER — TRAINING")
    print("=" * 55)

    # 1. Load
    X, y, le = load_dataset()

    # 2. Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 3. Augment training set
    X_train_aug, y_train_aug = augment(X_train, y_train, factor=3)
    print(f"\n[INFO] Training samples after augmentation: {len(X_train_aug)}")

    # 4. Compare models
    pipes = build_pipelines()
    best_name, best_pipe = select_best_model(pipes, X_train_aug, y_train_aug)

    # 5. Fit best model on full augmented training set
    print(f"\n[INFO] Fitting {best_name} on full training set …")
    best_pipe.fit(X_train_aug, y_train_aug)

    # 6. Evaluate on test set
    test_acc = evaluate(best_pipe, X_test, y_test, le)

    # 7. Save
    save_model(best_pipe, le, MODEL_PATH)

    # 8. Quick sanity check
    print("\n[INFO] Sanity check — sample predictions on test set:")
    indices = np.random.choice(len(X_test), min(6, len(X_test)), replace=False)
    for idx in indices:
        pred   = best_pipe.predict([X_test[idx]])[0]
        actual = y_test[idx]
        status = "✔" if pred == actual else "✘"
        print(f"  {status}  actual={le.classes_[actual]:12s}  "
              f"predicted={le.classes_[pred]}")

    print("\n" + "=" * 55)
    print(f"  Training complete!  Test accuracy: {test_acc * 100:.2f}%")
    print("=" * 55)
    print("\n[NEXT] Run  python gesture_controller.py  to start the controller.\n")


if __name__ == "__main__":
    main()
