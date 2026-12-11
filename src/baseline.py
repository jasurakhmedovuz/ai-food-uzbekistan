"""
MEMBER 3 — Baselines. Every CNN must beat these on the SAME test.csv.

  python -m src.baseline            # runs all baselines and logs them
  python -m src.baseline --only majority hog_logreg

Experiments logged to experiments/results_log.csv:
  E0a_majority      always predicts the most frequent training class
  E0b_random        random guess with training class frequencies (seeded)
  E1a_hog_logreg    hand-crafted features (HSV colour histogram + HOG) + Logistic Regression
  E1b_hog_rf        same features + Random Forest

Why these? They answer the professor's question "is your CNN actually
learning anything beyond colour?" — HSV histograms capture colour, HOG
captures shape/edges, so a CNN must beat this to justify its cost.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from PIL import Image

from src.common import (CLASSES, EXPERIMENTS_DIR, SEED, TEST_CSV, TRAIN_CSV, VAL_CSV,
                        compute_metrics, log_result, read_manifest, set_seed)
from src.preprocessing import load_rgb

FEAT_SIZE = 128  # baseline features are computed at 128x128 (fast on CPU)


def extract_features(img: Image.Image) -> np.ndarray:
    """HSV colour histograms (3 x 32 bins) + HOG (9 orientations, 16px cells)."""
    from skimage.feature import hog

    img = img.resize((FEAT_SIZE, FEAT_SIZE), Image.Resampling.BILINEAR)
    hsv = np.asarray(img.convert("HSV"))
    hist = [np.histogram(hsv[..., c], bins=32, range=(0, 256), density=True)[0] for c in range(3)]
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    hog_feat = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                   block_norm="L2-Hys", feature_vector=True)
    return np.concatenate([*hist, hog_feat]).astype(np.float32)


def featurize(df) -> np.ndarray:
    feats = []
    for i, p in enumerate(df["abspath"]):
        feats.append(extract_features(load_rgb(p)))
        if (i + 1) % 500 == 0:
            print(f"    features {i + 1}/{len(df)}")
    return np.stack(feats)


def _log(exp_id, name, model_type, val_m, test_m, inf_ms, train_s, params, notes):
    log_result({
        "exp_id": exp_id, "name": name, "model_type": model_type,
        "train_data": "all train", "augmentation": "none", "epochs": "",
        "params": params, "train_time_s": f"{train_s:.1f}" if train_s else "",
        "val_accuracy": f"{val_m['accuracy']:.4f}", "val_macro_f1": f"{val_m['macro_f1']:.4f}",
        "test_accuracy": f"{test_m['accuracy']:.4f}", "test_macro_f1": f"{test_m['macro_f1']:.4f}",
        "inference_ms": f"{inf_ms:.2f}" if inf_ms else "", "device": "cpu",
        "notes": notes,
    })


def run(only=None) -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    set_seed(SEED)
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test = read_manifest(TRAIN_CSV), read_manifest(VAL_CSV), read_manifest(TEST_CSV)
    y_tr, y_va, y_te = (d["label_idx"].to_numpy() for d in (train, val, test))
    want = lambda k: only is None or k in only  # noqa: E731

    # ---- trivial baselines ------------------------------------------------- #
    counts = np.bincount(y_tr, minlength=len(CLASSES))
    if want("majority"):
        maj = int(counts.argmax())
        _log("E0a_majority", "Majority class", "trivial",
             compute_metrics(y_va, np.full_like(y_va, maj)),
             compute_metrics(y_te, np.full_like(y_te, maj)), 0.0, 0.0, "",
             f"always predicts '{CLASSES[maj]}'")
    if want("random"):
        rng = np.random.default_rng(SEED)
        prior = counts / counts.sum()
        _log("E0b_random", "Random (class prior)", "trivial",
             compute_metrics(y_va, rng.choice(len(CLASSES), len(y_va), p=prior)),
             compute_metrics(y_te, rng.choice(len(CLASSES), len(y_te), p=prior)), 0.0, 0.0, "",
             "chance level ~ 1/7 for balanced classes")

    if not (want("hog_logreg") or want("hog_rf")):
        return

    # ---- feature baselines ------------------------------------------------- #
    print("[baseline] extracting HSV-histogram + HOG features ...")
    t0 = time.perf_counter()
    X_tr, X_va, X_te = featurize(train), featurize(val), featurize(test)
    feat_s = time.perf_counter() - t0
    print(f"[baseline] feature dim = {X_tr.shape[1]}, extraction took {feat_s:.1f}s")

    models = {
        "hog_logreg": ("E1a_hog_logreg", "HSV-hist + HOG + LogisticRegression",
                       make_pipeline(StandardScaler(),
                                     LogisticRegression(C=0.1, max_iter=3000))),
        "hog_rf": ("E1b_hog_rf", "HSV-hist + HOG + RandomForest",
                   RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED,
                                          class_weight="balanced")),
    }
    sample_paths = test["abspath"].tolist()[:50]
    for key, (exp_id, name, clf) in models.items():
        if not want(key):
            continue
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0
        val_m = compute_metrics(y_va, clf.predict(X_va))
        test_m = compute_metrics(y_te, clf.predict(X_te))
        # end-to-end latency per image: load + features + predict
        t0 = time.perf_counter()
        for p in sample_paths:
            clf.predict(extract_features(load_rgb(p))[None])
        inf_ms = (time.perf_counter() - t0) * 1000 / max(1, len(sample_paths))
        _log(exp_id, name, "classical_ml", val_m, test_m, inf_ms, train_s,
             "", f"hand-crafted features={X_tr.shape[1]}d")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Member 3: baselines")
    p.add_argument("--only", nargs="*", choices=["majority", "random", "hog_logreg", "hog_rf"])
    args = p.parse_args(argv)
    run(args.only)
    print("[baseline] done. Next: python -m src.train --all")


if __name__ == "__main__":
    main()
