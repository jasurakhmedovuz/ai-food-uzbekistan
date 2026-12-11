"""
Shared configuration, paths, metrics and experiment logging.

Owner: shared (changes go through a Pull Request reviewed by at least one other member).
Every other module imports from here so that ALL experiments use the same
class list, the same seed, the same split files and the same metric code.
"""
from __future__ import annotations

import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# Code lives in the repo; data/models/experiments live in WORKDIR.
# WORKDIR defaults to the repo root. Set UZFOOD_WORKDIR=/some/tmp/dir to run
# the pipeline somewhere else (used by scripts/smoke_test.sh).
REPO_ROOT = Path(__file__).resolve().parent.parent
WORKDIR = Path(os.environ.get("UZFOOD_WORKDIR", REPO_ROOT)).resolve()

DATA_DIR = WORKDIR / "data"
SOURCES_DIR = DATA_DIR / "sources"        # input: data/sources/<source_name>/<class>/*.jpg
RAW_DIR = DATA_DIR / "raw"                # Member 1 output: merged, renamed images
PROCESSED_DIR = DATA_DIR / "processed"    # Member 2 output: cleaned, resized images
SPLITS_DIR = DATA_DIR / "splits"          # Member 1 output: train/val/test CSV manifests
MODELS_DIR = WORKDIR / "models"
EXPERIMENTS_DIR = WORKDIR / "experiments"
DOCS_DIR = WORKDIR / "docs"

CLEAN_MANIFEST = PROCESSED_DIR / "clean_manifest.csv"
TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "val.csv"
TEST_CSV = SPLITS_DIR / "test.csv"
RESULTS_LOG = EXPERIMENTS_DIR / "results_log.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_uzbek_food_model.pth"
NUTRITION_DB_PATH = REPO_ROOT / "src" / "nutrition_db.json"

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
# The canonical, ordered class list. Index in this list == label id.
CLASSES: List[str] = [
    "achichuk",
    "lagman",
    "manti",
    "plov",
    "samsa",
    "shashlik",
    "shurpa",
]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

# Folder names people actually use -> canonical class name.
CLASS_ALIASES: Dict[str, str] = {
    "plov": "plov", "osh": "plov", "palov": "plov", "pilaf": "plov", "pilau": "plov",
    "samsa": "samsa", "somsa": "samsa", "samosa_uzbek": "samsa",
    "lagman": "lagman", "lagmon": "lagman", "laghman": "lagman", "lag'mon": "lagman",
    "shashlik": "shashlik", "shashlyk": "shashlik", "kabob": "shashlik", "kebab": "shashlik",
    "manti": "manti", "manty": "manti", "mantu": "manti",
    "shurpa": "shurpa", "shorva": "shurpa", "sho'rva": "shurpa", "shorpa": "shurpa", "chorba": "shurpa",
    "manty": "manti", "sorpa": "shurpa", "shorpo": "shurpa",
    "lagman_without_soup": "lagman", "lagman_fried": "lagman", "lagman_with_soup": "lagman",
    "achichuk": "achichuk", "achchiq-chuchuk": "achichuk", "achchiqchuchuk": "achichuk",
    "achik_chuchuk": "achichuk", "achichuk_salad": "achichuk",
}

# Main public dataset: Central Asian Food Dataset (CAFD, ISSAI / Nazarbayev University).
# Imported into data/sources/cafd/ by `python -m src.data_collection download-cafd`.
MAIN_SOURCE_NAME = "cafd"
# Optional extra sources you add yourselves (kept first when classes are balanced).
EXTENSION_SOURCES = ["extra"]

# --------------------------------------------------------------------------- #
# Image settings (single source of truth for train AND inference)
# --------------------------------------------------------------------------- #
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SEED = 42


# Keyword rules for datasets with fine-grained class names (e.g. CAFD has
# "shashlik_beef", "shashlik_chicken_with_vegetables", "lagman_fried" ...).
# Checked in order; first match wins. Anything else is ignored.
CLASS_KEYWORDS = [
    ("achichuk", "achichuk"), ("achchiq", "achichuk"),
    ("plov", "plov"), ("palov", "plov"),
    ("samsa", "samsa"), ("somsa", "samsa"),
    ("lagman", "lagman"), ("lagmon", "lagman"),
    ("shashlik", "shashlik"), ("shashlyk", "shashlik"),
    ("manty", "manti"), ("manti", "manti"),
    ("sorpa", "shurpa"), ("shurpa", "shurpa"), ("shorva", "shurpa"), ("shorpo", "shurpa"),
]


def normalize_class_name(name: str) -> Optional[str]:
    """Map a folder name like 'Osh', '12_shashlik_beef' or 'Lagman fried' to one of
    our 7 canonical classes, or None if it is not one of our dishes."""
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    key = key.lstrip("0123456789_")          # "0achichuk", "12_plov" -> "achichuk", "plov"
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    for kw, cls in CLASS_KEYWORDS:
        if kw in key:
            return cls
    return None


def set_seed(seed: int = SEED) -> None:
    """Make Python, NumPy and (if installed) PyTorch deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dirs() -> None:
    for d in (DATA_DIR, SOURCES_DIR, RAW_DIR, PROCESSED_DIR, SPLITS_DIR,
              MODELS_DIR, EXPERIMENTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Metrics (identical for baselines and CNNs)
# --------------------------------------------------------------------------- #
def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    y_true = list(y_true)
    y_pred = list(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # labels=all classes so a class that is never predicted still counts as F1=0
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(len(CLASSES))),
                                   average="macro", zero_division=0)),
    }


RESULTS_COLUMNS = [
    "timestamp", "exp_id", "name", "model_type", "train_data", "augmentation",
    "epochs", "params", "train_time_s", "val_accuracy", "val_macro_f1",
    "test_accuracy", "test_macro_f1", "inference_ms", "device", "notes",
]


def log_result(row: Dict) -> None:
    """Append one experiment row to experiments/results_log.csv."""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
    for k in RESULTS_COLUMNS:
        row.setdefault(k, "")
    new_file = not RESULTS_LOG.exists()
    with open(RESULTS_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"[log] {row['exp_id']}: test_acc={_fmt(row['test_accuracy'])} "
          f"test_macroF1={_fmt(row['test_macro_f1'])} -> {RESULTS_LOG}")


def _fmt(x) -> str:
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)


def read_manifest(path: Path):
    """Read a split CSV (filepath,label,label_idx,source,md5,dhash) as DataFrame."""
    import pandas as pd

    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run the data pipeline first:\n"
            "  python -m src.data_collection collect\n"
            "  python -m src.preprocessing clean\n"
            "  python -m src.data_collection split")
    df = pd.read_csv(path)
    # filepaths are stored relative to WORKDIR so the repo is portable
    df["abspath"] = df["filepath"].apply(lambda p: str((WORKDIR / p).resolve()))
    return df


def measure_latency_ms(fn, inputs: list, warmup: int = 3) -> float:
    """Average wall-clock latency of fn(x) in ms over `inputs` (batch size 1)."""
    if not inputs:
        return float("nan")
    for x in inputs[:warmup]:
        fn(x)
    t0 = time.perf_counter()
    for x in inputs:
        fn(x)
    return (time.perf_counter() - t0) * 1000.0 / len(inputs)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
