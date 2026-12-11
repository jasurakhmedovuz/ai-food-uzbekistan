"""
MEMBER 2 — Cleaning, preprocessing, augmentation and the PyTorch Dataset.

Sub-commands
------------
  python -m src.preprocessing clean       # data/raw -> data/processed (+ clean_manifest.csv)
  python -m src.preprocessing visualize   # docs/figures/before_vs_after.png for the slides

What `clean` does, in order:
  1. Tries to fully decode every image (catches truncated / corrupted / fake files).
  2. Rejects images that are too small (< --min-size px on the short side, default 80).
  3. Converts everything to 3-channel RGB (handles PNG alpha, grayscale, CMYK, EXIF rotation).
  4. Removes exact duplicates (MD5 of pixels) and near-duplicates (64-bit dHash,
     Hamming distance <= --hash-threshold) — implemented by us with NumPy.
  5. Resizes so the short side is 256 px (keeps aspect ratio; training then crops/resizes to 224).
  6. Writes data/processed/clean_manifest.csv and a cleaning report.

This module also provides the transforms and Dataset used by train.py and
inference.py, so training and inference preprocessing can never drift apart.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

from src.common import (CLASSES, CLASS_TO_IDX, CLEAN_MANIFEST, DOCS_DIR, IMAGE_EXTENSIONS,
                        IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, PROCESSED_DIR, RAW_DIR, SEED,
                        TRAIN_CSV, WORKDIR, read_manifest, save_json)

STORE_SHORT_SIDE = 256  # size we store cleaned images at (a bit larger than 224 for random crops)


# --------------------------------------------------------------------------- #
# Hashing (our own implementation, no imagehash dependency)
# --------------------------------------------------------------------------- #
def dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Difference hash: shrink to (hash_size+1)x hash_size grayscale, compare
    neighbouring pixels -> 64 bits. Robust to resizing/re-compression, so it
    finds the same photo saved twice at different sizes/qualities."""
    g = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_to_all(h: int, hashes: np.ndarray) -> np.ndarray:
    """Vectorised Hamming distance between one 64-bit hash and an array of hashes."""
    if hashes.size == 0:
        return np.zeros(0, dtype=np.int32)
    x = np.bitwise_xor(hashes, np.uint64(h))
    return _POPCOUNT8[x.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def load_rgb(path_or_file) -> Image.Image:
    """Open any image robustly: full decode, EXIF orientation, RGB."""
    with Image.open(path_or_file) as im:
        im.load()  # forces full decode -> raises on truncated files
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return im.convert("RGB")


def resize_short_side(img: Image.Image, short: int) -> Image.Image:
    w, h = img.size
    if min(w, h) <= short:
        return img
    scale = short / min(w, h)
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------- #
# clean
# --------------------------------------------------------------------------- #
def cmd_clean(args) -> None:
    import pandas as pd

    if not RAW_DIR.exists():
        sys.exit(f"{RAW_DIR} missing. Run: python -m src.data_collection collect")
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True)

    kept, removed = [], []
    hashes = np.zeros(0, dtype=np.uint64)
    hash_owner: list[str] = []
    seen_md5: dict[str, str] = {}
    reasons = Counter()

    files = sorted(p for p in RAW_DIR.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    print(f"[clean] scanning {len(files)} files in {RAW_DIR}")

    for i, path in enumerate(files, 1):
        cls = path.parent.name
        if cls not in CLASS_TO_IDX:
            continue
        source = path.name.split("__", 1)[0] if "__" in path.name else "unknown"

        # 1-3: decode, size check, RGB
        try:
            img = load_rgb(path)
        except Exception as e:  # noqa: BLE001 — any decode error = corrupted
            removed.append({"file": str(path), "reason": "corrupted", "detail": repr(e)[:120]})
            reasons["corrupted"] += 1
            continue
        if min(img.size) < args.min_size:
            removed.append({"file": str(path), "reason": "too_small", "detail": str(img.size)})
            reasons["too_small"] += 1
            continue
        if np.asarray(img.resize((32, 32))).std() < 3:
            removed.append({"file": str(path), "reason": "blank_image", "detail": ""})
            reasons["blank_image"] += 1
            continue

        # 4: exact duplicates on decoded pixels (catches same image re-saved as PNG)
        small = img.resize((64, 64))
        md5 = hashlib.md5(small.tobytes()).hexdigest()
        if md5 in seen_md5:
            removed.append({"file": str(path), "reason": "exact_duplicate", "detail": seen_md5[md5]})
            reasons["exact_duplicate"] += 1
            continue

        # 4b: near duplicates (perceptual hash)
        h = dhash(img)
        if hashes.size:
            dist = hamming_to_all(h, hashes)
            j = int(dist.argmin())
            if dist[j] <= args.hash_threshold:
                other = hash_owner[j]
                detail = f"d={int(dist[j])} vs {other}"
                if Path(other).parent.name != cls:
                    detail += " (DIFFERENT CLASS — check labels!)"
                removed.append({"file": str(path), "reason": "near_duplicate", "detail": detail})
                reasons["near_duplicate"] += 1
                continue

        # 5: resize + save
        out_dir = PROCESSED_DIR / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (path.stem + ".jpg")
        resize_short_side(img, STORE_SHORT_SIDE).save(out_path, quality=92)

        seen_md5[md5] = str(path)
        hashes = np.append(hashes, np.uint64(h))
        hash_owner.append(str(path))
        kept.append({
            "filepath": str(out_path.relative_to(WORKDIR)),
            "label": cls,
            "source": source,
            "md5": md5,
            "dhash": f"{h:016x}",
            "orig_width": img.size[0],
            "orig_height": img.size[1],
            "raw_path": str(path.relative_to(WORKDIR)),
        })
        if i % 500 == 0:
            print(f"  ... {i}/{len(files)}")

    pd.DataFrame(kept).to_csv(CLEAN_MANIFEST, index=False)
    pd.DataFrame(removed, columns=["file", "reason", "detail"]).to_csv(
        PROCESSED_DIR / "removed_images.csv", index=False)
    per_class = Counter(k["label"] for k in kept)
    report = {"scanned": len(files), "kept": len(kept), "removed": len(removed),
              "removed_by_reason": dict(reasons),
              "kept_per_class": {c: per_class.get(c, 0) for c in CLASSES},
              "hash_threshold": args.hash_threshold, "min_size": args.min_size}
    save_json(report, PROCESSED_DIR / "cleaning_report.json")

    print(f"[clean] kept {len(kept)} / {len(files)}; removed: {dict(reasons)}")
    print(f"[clean] -> {CLEAN_MANIFEST}")
    print("[clean] Next: python -m src.data_collection split")


# --------------------------------------------------------------------------- #
# Transforms + Dataset (imported by train.py / inference.py)
# --------------------------------------------------------------------------- #
def get_eval_transform(img_size: int = IMG_SIZE):
    from torchvision import transforms as T

    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_train_transform(augment="standard", img_size: int = IMG_SIZE):
    """augment: "none" | "standard" | "strong" (True == "standard", False == "none").

    Augmentations chosen for food photos:
    - flips/rotations: plates are photographed from any angle
    - ColorJitter: different lighting (restaurant vs. home vs. phone)
    - hue jitter kept SMALL because colour is a key cue (red achichuk vs. brown shurpa)
    - "strong" adds tighter crops, vertical flips and RandomErasing (simulates
      a spoon/hand/bread covering part of the dish) — more regularisation
    """
    from torchvision import transforms as T

    if augment is True:
        augment = "standard"
    if augment in (False, None, "none"):
        return get_eval_transform(img_size)
    strong = augment == "strong"
    ops = [
        T.RandomResizedCrop(img_size, scale=(0.5 if strong else 0.65, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(p=0.5),
    ]
    if strong:
        ops.append(T.RandomVerticalFlip(p=0.2))
    ops += [
        T.RandomRotation(degrees=20 if strong else 15),
        T.ColorJitter(brightness=0.3 if strong else 0.25, contrast=0.3 if strong else 0.25,
                      saturation=0.3 if strong else 0.25, hue=0.02),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if strong:
        ops.append(T.RandomErasing(p=0.25, scale=(0.02, 0.15)))
    return T.Compose(ops)


def denormalize(t):
    """Tensor (3,H,W) normalised -> numpy HxWx3 in [0,1] for plotting."""
    mean = np.array(IMAGENET_MEAN)[:, None, None]
    std = np.array(IMAGENET_STD)[:, None, None]
    arr = t.detach().cpu().numpy() * std + mean
    return np.clip(arr.transpose(1, 2, 0), 0, 1)


class UzbekFoodDataset:
    """Map-style PyTorch dataset over a split CSV manifest."""

    def __init__(self, df, transform=None):
        self.paths = df["abspath"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform or get_eval_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_rgb(self.paths[idx])
        return self.transform(img), self.labels[idx]


def build_dataset(csv_path: Path, augment="none", exclude_sources: Optional[list] = None,
                  img_size: int = IMG_SIZE):
    df = read_manifest(csv_path)
    if exclude_sources:
        df = df[~df["source"].isin(exclude_sources)].reset_index(drop=True)
    tf = get_train_transform(augment, img_size)
    return UzbekFoodDataset(df, tf), df


# --------------------------------------------------------------------------- #
# visualize
# --------------------------------------------------------------------------- #
def cmd_visualize(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    torch.manual_seed(SEED)
    df = read_manifest(TRAIN_CSV)
    examples = df.groupby("label").head(1).head(args.n_classes)
    eval_tf, aug_tf, strong_tf = (get_eval_transform(), get_train_transform("standard"),
                                  get_train_transform("strong"))

    cols = ["Raw (as collected)", "Cleaned + 224x224 + normalised", "Standard augmentation",
            "Strong augmentation"]
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3 * len(examples)))
    axes = np.atleast_2d(axes)
    import pandas as pd

    raw_lookup = {}
    if CLEAN_MANIFEST.exists():
        cm = pd.read_csv(CLEAN_MANIFEST)
        raw_lookup = dict(zip(cm["filepath"], cm["raw_path"]))
    for r, (_, row) in enumerate(examples.iterrows()):
        raw_rel = raw_lookup.get(row["filepath"])
        raw_path = WORKDIR / raw_rel if raw_rel and (WORKDIR / raw_rel).exists() else row["abspath"]
        with Image.open(raw_path) as raw:
            raw_rgb = ImageOps.exif_transpose(raw).convert("RGB")
        clean = load_rgb(row["abspath"])
        panels = [np.asarray(raw_rgb), denormalize(eval_tf(clean)),
                  denormalize(aug_tf(clean)), denormalize(strong_tf(clean))]
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{row['label']}\n{raw_rgb.size[0]}x{raw_rgb.size[1]}", fontsize=10)
    fig.suptitle("Uzbek Food AI — preprocessing pipeline (before vs after)", fontsize=13)
    fig.tight_layout()
    out = DOCS_DIR / "figures" / "before_vs_after.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[visualize] -> {out}")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Member 2: cleaning & preprocessing")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("clean")
    s.add_argument("--min-size", type=int, default=80, help="min short side in px")
    s.add_argument("--hash-threshold", type=int, default=4,
                   help="max Hamming distance (of 64 bits) to call two images near-duplicates")
    s.set_defaults(func=cmd_clean)

    s = sub.add_parser("visualize")
    s.add_argument("--n-classes", type=int, default=4)
    s.set_defaults(func=cmd_visualize)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
