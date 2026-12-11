"""
MEMBER 1 — Data collection, merging, balancing and the deterministic split.

Sub-commands
------------
  python -m src.data_collection download-cafd             # main dataset (Hugging Face, ~1 GB)
  python -m src.data_collection import-folder PATH        # ...or a manually downloaded/unzipped copy
  python -m src.data_collection collect                   # merge data/sources/* -> data/raw/<class>/
  python -m src.data_collection split                     # clean_manifest.csv -> train/val/test.csv (70/15/15)
  python -m src.data_collection stats                     # dataset statistics (+ chart for slides)
  python -m src.data_collection make-smoke-data           # synthetic images ONLY for pipeline testing

Pipeline order (important for leakage):
  collect  ->  (Member 2) preprocessing clean  ->  split  ->  stats
We split AFTER de-duplication, so a duplicate photo can never end up in both
train and test.

Input layout (folder names are mapped by src/common.py normalize_class_name):
  data/sources/cafd/<class>/*.jpg     Central Asian Food Dataset, sub-classes merged into our 7
  data/sources/<anything>/<class>/    any other image source you add (optional)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.common import (CLASSES, CLASS_TO_IDX, CLEAN_MANIFEST, EXTENSION_SOURCES,
                        IMAGE_EXTENSIONS, MAIN_SOURCE_NAME, RAW_DIR, SEED, SOURCES_DIR, SPLITS_DIR, TEST_CSV,
                        TRAIN_CSV, VAL_CSV, WORKDIR, ensure_dirs, normalize_class_name,
                        save_json)

# --------------------------------------------------------------------------- #
# download-cafd / import-folder
# --------------------------------------------------------------------------- #
CAFD_REPO = "issai/Central_Asian_Food_Dataset"


def _save_mapped(img, cafd_class: str, out_root: Path, counter: Counter, idx: int) -> None:
    cls = normalize_class_name(cafd_class)
    if cls is None:
        counter[f"(ignored) {cafd_class}"] += 1
        return
    out = out_root / cls
    out.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in cafd_class.lower()).strip("_")
    img.convert("RGB").save(out / f"{safe}_{idx:06d}.jpg", quality=95)
    counter[f"{cafd_class} -> {cls}"] += 1


def _print_import_summary(counter: Counter, out_root: Path) -> None:
    used = {k: v for k, v in counter.items() if not k.startswith("(ignored)")}
    ignored = {k: v for k, v in counter.items() if k.startswith("(ignored)")}
    print("\n[import] mapped sub-classes:")
    for k in sorted(used):
        print(f"   {used[k]:>6}  {k}")
    print(f"[import] ignored {sum(ignored.values())} images from {len(ignored)} other dishes "
          "(not in our 7 classes)")
    per_cls = Counter()
    for k, v in used.items():
        per_cls[k.split(" -> ")[1]] += v
    print("\n[import] images per OUR class:")
    for c in CLASSES:
        flag = "   <-- MISSING (check the mapping in src/common.py)" if per_cls[c] == 0 else ""
        print(f"   {c:<10} {per_cls[c]:>6}{flag}")
    print(f"[import] -> {out_root}")


def cmd_download_cafd(args) -> None:
    """Download CAFD with the Hugging Face `datasets` library and keep only our dishes.
    We merge CAFD's own train/valid/test and re-split later ourselves (after de-dup)."""
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("Run: pip install datasets")
    out_root = SOURCES_DIR / args.source_name
    if out_root.exists():
        shutil.rmtree(out_root)
    print(f"[cafd] loading '{args.repo}' (first time downloads ~1 GB, then cached) ...")
    ds = load_dataset(args.repo)
    counter, idx = Counter(), 0
    for split_name, split in ds.items():
        label_feat = split.features.get("label")
        names = getattr(label_feat, "names", None)
        img_col = "image" if "image" in split.column_names else split.column_names[0]
        print(f"[cafd] split '{split_name}': {len(split)} images")
        for row in split:
            label = row.get("label")
            name = names[label] if names is not None else str(label)
            _save_mapped(row[img_col], name, out_root, counter, idx)
            idx += 1
    _print_import_summary(counter, out_root)


def cmd_import_folder(args) -> None:
    """Import any folder tree whose sub-folder names are dish names
    (e.g. an unzipped CAFD download from GitHub/figshare)."""
    from PIL import Image

    src = Path(args.path)
    if not src.is_dir():
        sys.exit(f"Not a folder: {src}")
    out_root = SOURCES_DIR / args.source_name
    if out_root.exists():
        shutil.rmtree(out_root)
    counter, idx = Counter(), 0
    for img_path in sorted(src.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            with Image.open(img_path) as im:
                im.load()
                _save_mapped(im, img_path.parent.name, out_root, counter, idx)
        except Exception:  # noqa: BLE001 — broken files are removed later by `clean` anyway
            counter[f"(ignored) unreadable:{img_path.parent.name}"] += 1
        idx += 1
    _print_import_summary(counter, out_root)


# --------------------------------------------------------------------------- #
# collect
# --------------------------------------------------------------------------- #
def _file_md5(path: Path, chunk: int = 1 << 16) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def cmd_collect(args) -> None:
    """Merge every source folder into data/raw/<class>/<source>__<md5[:12]>.<ext>.

    * Folder names are normalised through CLASS_ALIASES ("Osh" -> plov).
    * The source name is encoded in the file name, so it survives cleaning and
      lets us report how many images came from each source.
    * Byte-identical files are skipped here already (cheap exact de-dup).
    """
    ensure_dirs()
    if not SOURCES_DIR.exists() or not any(SOURCES_DIR.iterdir()):
        sys.exit(f"No sources found in {SOURCES_DIR}. Put images in "
                 f"data/sources/<source>/<class>/ (see README).")

    if args.reset and RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    seen_md5 = set()
    log_rows = []
    counts = Counter()
    skipped_unknown = Counter()

    for source_dir in sorted(p for p in SOURCES_DIR.iterdir() if p.is_dir()):
        source = source_dir.name
        for class_dir in sorted(p for p in source_dir.iterdir() if p.is_dir()):
            cls = normalize_class_name(class_dir.name)
            if cls is None:
                skipped_unknown[f"{source}/{class_dir.name}"] += 1
                continue
            # rglob: allow nested sub-folders
            for img in sorted(class_dir.rglob("*")):
                if not img.is_file() or img.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                md5 = _file_md5(img)
                if md5 in seen_md5:
                    log_rows.append([str(img), cls, source, md5, "skipped_exact_duplicate"])
                    continue
                seen_md5.add(md5)
                dst_dir = RAW_DIR / cls
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"{source}__{md5[:12]}{img.suffix.lower()}"
                shutil.copy2(img, dst)
                counts[(cls, source)] += 1
                log_rows.append([str(img), cls, source, md5, "copied"])

    with open(RAW_DIR / "collection_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["original_path", "class", "source", "md5", "status"])
        w.writerows(log_rows)

    print("\n[collect] images per class / source:")
    sources = sorted({s for _, s in counts})
    print(f"  {'class':<10}" + "".join(f"{s:>10}" for s in sources) + f"{'total':>8}")
    for cls in CLASSES:
        row = [counts[(cls, s)] for s in sources]
        print(f"  {cls:<10}" + "".join(f"{n:>10}" for n in row) + f"{sum(row):>8}")
    missing = [c for c in CLASSES if sum(counts[(c, s)] for s in sources) == 0]
    if missing:
        print(f"\n[collect] WARNING: no images for classes: {missing}")
    if skipped_unknown:
        print(f"[collect] Ignored unknown class folders: {dict(skipped_unknown)}")
    print(f"[collect] Done -> {RAW_DIR}. Next: python -m src.preprocessing clean")


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #
def _read_clean_manifest():
    import pandas as pd

    if not CLEAN_MANIFEST.exists():
        sys.exit(f"{CLEAN_MANIFEST} not found. Run: python -m src.preprocessing clean")
    return pd.read_csv(CLEAN_MANIFEST)


def _balance(df, max_ratio: float, max_per_class, rng: np.random.Generator):
    """Cap every class at min(max_ratio * smallest class, max_per_class).

    Images from EXTENSION_SOURCES (collected by us) are kept preferentially.
    The remaining imbalance is handled by class-weighted loss in train.py.
    """
    import pandas as pd

    sizes = df.groupby("label").size()
    cap = int(np.floor(sizes.min() * max_ratio))
    if max_per_class:
        cap = min(cap, int(max_per_class))
    parts = []
    for cls, g in df.groupby("label"):
        if len(g) <= cap:
            parts.append(g)
            continue
        local = g[g["source"].isin(EXTENSION_SOURCES)]
        other = g[~g["source"].isin(EXTENSION_SOURCES)]
        n_other = max(0, cap - len(local))
        keep_other = other.iloc[rng.permutation(len(other))[:n_other]]
        parts.append(pd.concat([local.iloc[:cap], keep_other]))
    out = pd.concat(parts).reset_index(drop=True)
    print(f"[split] balancing: sizes before={sizes.to_dict()}")
    print(f"[split] cap per class={cap} (max_ratio={max_ratio}, max_per_class={max_per_class}); "
          f"{len(df)} -> {len(out)} images")
    return out


def _stratified_split(df, ratios, rng: np.random.Generator):
    """Per-class shuffle + cut, so every split has the same class proportions."""
    train_idx, val_idx, test_idx = [], [], []
    for _, g in df.groupby("label"):
        idx = g.index.to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_test = max(1, int(round(n * ratios[2])))
        n_val = max(1, int(round(n * ratios[1])))
        test_idx += list(idx[:n_test])
        val_idx += list(idx[n_test:n_test + n_val])
        train_idx += list(idx[n_test + n_val:])
    return df.loc[train_idx], df.loc[val_idx], df.loc[test_idx]


def cmd_split(args) -> None:
    df = _read_clean_manifest()
    df = df[df["label"].isin(CLASSES)].copy()
    # Sort first so the result depends only on the data + seed, never on
    # file-system ordering -> identical split on every member's laptop.
    df = df.sort_values("filepath").reset_index(drop=True)
    rng = np.random.default_rng(args.seed)

    if args.balance:
        df = _balance(df, args.max_ratio, args.max_per_class, rng)

    if (df.groupby("label").size() < 7).any():
        sys.exit("[split] Every class needs at least 7 images for a 70/15/15 split.")

    train, val, test = _stratified_split(df, (0.70, 0.15, 0.15), rng)

    # ---- Leakage guards ---------------------------------------------------- #
    for a_name, a, b_name, b in [("train", train, "test", test), ("train", train, "val", val),
                                 ("val", val, "test", test)]:
        overlap = set(a["md5"]) & set(b["md5"])
        assert not overlap, f"LEAKAGE: {len(overlap)} identical images in {a_name} and {b_name}"
        overlap = set(a["filepath"]) & set(b["filepath"])
        assert not overlap, f"LEAKAGE: same file in {a_name} and {b_name}"

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["filepath", "label", "label_idx", "source", "md5", "dhash"]
    for name, part, path in [("train", train, TRAIN_CSV), ("val", val, VAL_CSV),
                             ("test", test, TEST_CSV)]:
        part = part.copy()
        part["label_idx"] = part["label"].map(CLASS_TO_IDX)
        part = part.sort_values(["label", "filepath"])
        part[cols].to_csv(path, index=False)
        print(f"[split] {name:<5}: {len(part):>5} images -> {path}")

    print("[split] The test split is now FROZEN. Every experiment must use "
          "data/splits/test.csv. Commit the three CSVs to git.")
    cmd_stats(args)


# --------------------------------------------------------------------------- #
# stats
# --------------------------------------------------------------------------- #
def cmd_stats(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from PIL import Image

    splits = {}
    for name, path in [("train", TRAIN_CSV), ("val", VAL_CSV), ("test", TEST_CSV)]:
        if not path.exists():
            sys.exit(f"{path} missing. Run `split` first.")
        splits[name] = pd.read_csv(path)

    stats = {"classes": CLASSES, "splits": {}}
    table = defaultdict(dict)
    for name, df in splits.items():
        per_class = df.groupby("label").size().reindex(CLASSES, fill_value=0)
        per_source = df.groupby("source").size().to_dict()
        stats["splits"][name] = {"total": int(len(df)),
                                 "per_class": {k: int(v) for k, v in per_class.items()},
                                 "per_source": {k: int(v) for k, v in per_source.items()}}
        for c, v in per_class.items():
            table[c][name] = int(v)

    # image size stats (sample of up to 300 images to stay fast)
    all_df = pd.concat(splits.values())
    sample = all_df.sample(min(300, len(all_df)), random_state=SEED)
    sizes = []
    for p in sample["filepath"]:
        try:
            with Image.open(WORKDIR / p) as im:
                sizes.append(im.size)
        except Exception:
            pass
    if sizes:
        w = np.array([s[0] for s in sizes]); h = np.array([s[1] for s in sizes])
        stats["image_size_sample"] = {"n": len(sizes), "mean_w": float(w.mean()),
                                      "mean_h": float(h.mean()), "min_w": int(w.min()),
                                      "min_h": int(h.min())}
    counts = all_df.groupby("label").size()
    stats["imbalance_ratio_max_over_min"] = float(counts.max() / max(1, counts.min()))
    save_json(stats, SPLITS_DIR / "dataset_stats.json")

    # Markdown table (paste straight into slides/README)
    lines = ["| Class | Train | Val | Test | Total |", "|---|---:|---:|---:|---:|"]
    for c in CLASSES:
        t = table[c]
        tot = t.get("train", 0) + t.get("val", 0) + t.get("test", 0)
        lines.append(f"| {c} | {t.get('train', 0)} | {t.get('val', 0)} | {t.get('test', 0)} | {tot} |")
    tot = {n: stats["splits"][n]["total"] for n in splits}
    lines.append(f"| **Total** | {tot['train']} | {tot['val']} | {tot['test']} | {sum(tot.values())} |")
    (SPLITS_DIR / "dataset_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Bar chart
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CLASSES))
    bottom = np.zeros(len(CLASSES))
    for name, color in [("train", "#2E6F95"), ("val", "#7FB3D5"), ("test", "#E3A33B")]:
        vals = np.array([table[c].get(name, 0) for c in CLASSES])
        ax.bar(x, vals, bottom=bottom, label=name, color=color)
        bottom += vals
    ax.set_xticks(x, CLASSES, rotation=20)
    ax.set_ylabel("images")
    ax.set_title("Uzbek Food AI — images per class and split")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(SPLITS_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    print("\n" + "\n".join(lines))
    print(f"\n[stats] -> {SPLITS_DIR / 'dataset_stats.json'}, dataset_stats.md, "
          f"class_distribution.png")


# --------------------------------------------------------------------------- #
# make-smoke-data (testing only)
# --------------------------------------------------------------------------- #
def cmd_make_smoke_data(args) -> None:
    """Generate synthetic, class-distinguishable images so the whole pipeline
    can be tested in 2 minutes before real data is ready.

    NEVER report results trained on this data. To protect your real dataset it
    refuses to run inside the repo unless UZFOOD_WORKDIR points elsewhere
    (scripts/smoke_test.sh does this automatically) or --force is given.
    """
    from PIL import Image, ImageDraw, ImageFilter

    from src.common import REPO_ROOT

    if WORKDIR == REPO_ROOT and not args.force:
        sys.exit("[smoke] Refusing to write synthetic images into the real data/ folder. "
                 "Use scripts/smoke_test.sh, or set UZFOOD_WORKDIR=/tmp/uzfood_smoke.")

    rng = np.random.default_rng(SEED)
    palette = {  # rough "dish colours" so classes are learnable
        "plov": (200, 140, 60), "samsa": (210, 170, 90), "lagman": (190, 80, 50),
        "shashlik": (120, 60, 40), "manti": (235, 225, 200), "shurpa": (170, 120, 70),
        "achichuk": (200, 40, 40),
    }
    shapes = ["ellipse", "rect", "lines", "triangle", "ellipse", "rect", "lines", "triangle"]
    n_written = 0
    for source, n in [(MAIN_SOURCE_NAME, args.n)]:
        for ci, cls in enumerate(CLASSES):
            out = SOURCES_DIR / source / cls
            out.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                w, h = int(rng.integers(260, 420)), int(rng.integers(260, 420))
                bg = tuple(int(v) for v in rng.integers(180, 255, 3))
                im = Image.new("RGB", (w, h), bg)
                d = ImageDraw.Draw(im)
                col = tuple(int(np.clip(v + rng.normal(0, 18), 0, 255)) for v in palette[cls])
                cx, cy = w // 2 + int(rng.integers(-30, 30)), h // 2 + int(rng.integers(-30, 30))
                r = int(min(w, h) * rng.uniform(0.25, 0.4))
                kind = shapes[ci]
                if kind == "ellipse":
                    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
                elif kind == "rect":
                    d.rectangle([cx - r, cy - r // 2, cx + r, cy + r // 2], fill=col)
                elif kind == "lines":
                    for k in range(8):
                        y = cy - r + k * r // 4
                        d.line([cx - r, y, cx + r, y], fill=col, width=6)
                else:
                    d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=col)
                if ci >= 4:  # second texture cue
                    for _ in range(25):
                        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
                        d.point((x0, y0), fill=(30, 120, 30))
                im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
                arr = np.asarray(im).astype(np.int16) + rng.normal(0, 6, (h, w, 3)).astype(np.int16)
                Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(
                    out / f"{cls}_{i:04d}.jpg", quality=90)
                n_written += 1
    # a corrupted file and an exact duplicate, to prove cleaning works
    main = SOURCES_DIR / MAIN_SOURCE_NAME / "plov"
    (main / "corrupted.jpg").write_bytes(b"not really a jpeg")
    shutil.copy(main / "plov_0000.jpg", main / "plov_dup_copy.jpg")
    print(f"[smoke] wrote {n_written} synthetic images to {SOURCES_DIR}. "
          "FOR PIPELINE TESTING ONLY — delete before using real data.")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Member 1: data collection & split")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download-cafd", help="download the Central Asian Food Dataset")
    s.add_argument("--repo", default=CAFD_REPO, help="HF dataset id or local imagefolder path")
    s.add_argument("--source-name", default=MAIN_SOURCE_NAME)
    s.set_defaults(func=cmd_download_cafd)

    s = sub.add_parser("import-folder", help="import an unzipped dataset folder")
    s.add_argument("path")
    s.add_argument("--source-name", default=MAIN_SOURCE_NAME)
    s.set_defaults(func=cmd_import_folder)

    s = sub.add_parser("collect", help="merge data/sources/* into data/raw/")
    s.add_argument("--no-reset", dest="reset", action="store_false",
                   help="keep existing data/raw content")
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("split", help="balanced, stratified 70/15/15 split")
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--no-balance", dest="balance", action="store_false")
    s.add_argument("--max-ratio", type=float, default=3.0,
                   help="max class size as a multiple of the smallest class")
    s.add_argument("--max-per-class", type=int, default=600,
                   help="absolute cap per class (keeps training time reasonable)")
    s.set_defaults(func=cmd_split)

    s = sub.add_parser("stats", help="dataset statistics")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("make-smoke-data", help="synthetic images for pipeline testing")
    s.add_argument("--n", type=int, default=40, help="images per class (public part)")
    s.add_argument("--force", action="store_true", help="allow writing into the repo's data/")
    s.set_defaults(func=cmd_make_smoke_data)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
