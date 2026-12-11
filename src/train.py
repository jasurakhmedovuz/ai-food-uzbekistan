"""
MEMBER 4 (part 2) — Training, experiment logging, model selection.

  python -m src.train --all                    # E2, E3, E4 (our own CNNs)
  python -m src.train --all --with-pretrained  # + E5 ResNet-18 fine-tune (reference only)
  python -m src.train --exp E3_cnn4_aug_sched --epochs 40
  python -m src.train --report-only            # rebuild table/confusion matrix from saved runs

Rules that make the comparison fair (say this in the presentation):
  * every experiment reads the SAME data/splits/test.csv (frozen by Member 1)
  * the test set is used ONCE per experiment, after training, never for decisions
  * the best epoch AND the winning experiment are chosen on VALIDATION macro-F1
  * same seed, same metric code (src/common.py) for baselines and CNNs

Outputs:
  models/<exp_id>.pth                       every experiment's best weights
  models/best_uzbek_food_model.pth          the selected model (used by the app)
  experiments/results_log.csv               one row per run (shared with baseline.py)
  experiments/<exp_id>_history.csv/.png     loss/accuracy/F1 curves per epoch
  experiments/comparison_table.md           table for the slides
  experiments/confusion_matrix.png          winner on the test set
  experiments/best_model_report.md          per-class report + most-confused pairs
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common import (BEST_MODEL_PATH, CLASSES, EXPERIMENTS_DIR, IMAGENET_MEAN, IMAGENET_STD,
                        IMG_SIZE, MODELS_DIR, RESULTS_LOG, SEED, TEST_CSV,
                        TRAIN_CSV, VAL_CSV, compute_metrics, log_result, set_seed)
from src.model import ARCHS, build_model, count_params
from src.preprocessing import build_dataset, get_eval_transform, load_rgb

# --------------------------------------------------------------------------- #
# Experiment definitions — change hyper-parameters HERE, not in the code below
# --------------------------------------------------------------------------- #
EXPERIMENTS: Dict[str, Dict] = {
    "E2_cnn2_noaug": {
        "name": "Custom 2-block CNN, no augmentation",
        "arch": "uzbekfoodnet_2block", "augment": "none",
        "optimizer": "adam", "lr": 1e-3, "weight_decay": 0.0, "scheduler": "none",
        "epochs": 20, "label_smoothing": 0.0, "patience": 6, "own_model": True,
    },
    "E3_cnn4_aug_sched": {
        "name": "UzbekFoodNet 4-block + augmentation + OneCycle LR",
        "arch": "uzbekfoodnet_4block", "augment": "standard",
        "optimizer": "adamw", "lr": 3e-3, "weight_decay": 5e-4, "scheduler": "onecycle",
        "epochs": 35, "label_smoothing": 0.1, "patience": 10, "own_model": True,
    },
    "E4_cnn4_wide_strongaug": {
        "name": "UzbekFoodNet-Wide + strong augmentation + longer OneCycle",
        "arch": "uzbekfoodnet_4block_wide", "augment": "strong",
        "optimizer": "adamw", "lr": 3e-3, "weight_decay": 1e-3, "scheduler": "onecycle",
        "epochs": 50, "label_smoothing": 0.1, "patience": 14, "own_model": True,
    },
    "E5_resnet18_finetune": {  # optional, REUSED ImageNet weights -> reference upper bound
        "name": "ResNet-18 ImageNet fine-tune (reused weights, reference)",
        "arch": "resnet18_finetune", "augment": "standard",
        "optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-4, "scheduler": "cosine",
        "epochs": 12, "label_smoothing": 0.1, "patience": 5, "own_model": False,
    },
}
OWN_EXPERIMENTS = [k for k, v in EXPERIMENTS.items() if v["own_model"]]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def class_weights(labels, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1 (handles remaining imbalance)."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    y_true, y_pred, total_loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        if criterion is not None:
            total_loss += criterion(logits, y).item() * x.size(0)
            n += x.size(0)
        y_true += y.tolist()
        y_pred += logits.argmax(1).tolist()
    m = compute_metrics(y_true, y_pred)
    m["loss"] = total_loss / n if n else float("nan")
    return m, np.array(y_true), np.array(y_pred)


def make_optimizer(cfg, model):
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9,
                               weight_decay=cfg["weight_decay"], nesterov=True)
    raise ValueError(cfg["optimizer"])


def make_scheduler(cfg, opt, steps_per_epoch: int, epochs: int):
    """Returns (scheduler, step_per_batch: bool)."""
    if cfg["scheduler"] == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=cfg["lr"], epochs=epochs, steps_per_epoch=steps_per_epoch,
            pct_start=0.25), True
    if cfg["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs), False
    return None, False


def measure_inference_ms(model, paths, device, n: int = 50) -> float:
    """End-to-end latency per image (load + preprocess + forward), batch size 1."""
    model.eval()
    tf = get_eval_transform()
    paths = paths[:n]

    def one(p):
        x = tf(load_rgb(p)).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return out

    for p in paths[:3]:
        one(p)  # warm-up
    t0 = time.perf_counter()
    for p in paths:
        one(p)
    return (time.perf_counter() - t0) * 1000 / max(1, len(paths))


def save_checkpoint(path: Path, model, exp_id: str, cfg: Dict, metrics: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arch_config = dict(ARCHS[cfg["arch"]])
    torch.save({
        "state_dict": model.state_dict(),
        "arch_config": arch_config,
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "exp_id": exp_id,
        "experiment": {k: v for k, v in cfg.items()},
        "metrics": metrics,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "torch_version": str(torch.__version__),
    }, path)


def plot_history(hist, exp_id: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame(hist)
    df.to_csv(EXPERIMENTS_DIR / f"{exp_id}_history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(df["epoch"], df["train_loss"], label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="val")
    axes[0].set_title("Cross-entropy loss"); axes[0].set_xlabel("epoch")
    axes[1].plot(df["epoch"], df["train_acc"], label="train acc")
    axes[1].plot(df["epoch"], df["val_acc"], label="val acc")
    axes[1].plot(df["epoch"], df["val_macro_f1"], label="val macro-F1", linestyle="--")
    axes[1].set_title("Accuracy / F1"); axes[1].set_xlabel("epoch"); axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(exp_id)
    fig.tight_layout()
    fig.savefig(EXPERIMENTS_DIR / f"{exp_id}_curves.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# One experiment
# --------------------------------------------------------------------------- #
def run_experiment(exp_id: str, args) -> Dict:
    cfg = dict(EXPERIMENTS[exp_id])
    if args.epochs:
        cfg["epochs"] = args.epochs
    set_seed(SEED)
    device = get_device()
    print(f"\n{'=' * 70}\n[train] {exp_id}: {cfg['name']}  (device={device})\n{'=' * 70}")

    train_ds, train_df = build_dataset(TRAIN_CSV, augment=cfg["augment"],
                                       exclude_sources=cfg.get("exclude_sources"))
    val_ds, _ = build_dataset(VAL_CSV)
    test_ds, test_df = build_dataset(TEST_CSV)
    sources = train_df["source"].value_counts().to_dict()
    print(f"[train] train={len(train_ds)} {sources} val={len(val_ds)} test={len(test_ds)}")

    pin = device.type == "cuda"
    g = torch.Generator(); g.manual_seed(SEED)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g,
                          num_workers=args.workers, pin_memory=pin, drop_last=len(train_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=pin)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=pin)

    model = build_model(cfg["arch"], num_classes=len(CLASSES)).to(device)
    n_params = count_params(model)
    weights = class_weights(train_df["label_idx"].to_numpy(), len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["label_smoothing"])
    eval_criterion = nn.CrossEntropyLoss()
    opt = make_optimizer(cfg, model)
    sched, per_batch = make_scheduler(cfg, opt, len(train_dl), cfg["epochs"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, best_epoch, bad_epochs, hist = -1.0, None, 0, 0, []
    t_start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run_loss, correct, seen = time.perf_counter(), 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            if sched is not None and per_batch:
                sched.step()
            run_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            seen += x.size(0)
        if sched is not None and not per_batch:
            sched.step()

        val_m, _, _ = evaluate(model, val_dl, device, eval_criterion)
        hist.append({"epoch": epoch, "train_loss": run_loss / seen, "train_acc": correct / seen,
                     "val_loss": val_m["loss"], "val_acc": val_m["accuracy"],
                     "val_macro_f1": val_m["macro_f1"], "lr": opt.param_groups[0]["lr"],
                     "epoch_s": time.perf_counter() - t0})
        flag = ""
        if val_m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = val_m["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            flag = "  *best*"
        else:
            bad_epochs += 1
        print(f"  ep {epoch:>3}/{cfg['epochs']}  loss {run_loss / seen:.3f}  "
              f"train_acc {correct / seen:.3f}  val_loss {val_m['loss']:.3f}  "
              f"val_acc {val_m['accuracy']:.3f}  val_F1 {val_m['macro_f1']:.3f}  "
              f"({hist[-1]['epoch_s']:.0f}s){flag}")
        if bad_epochs >= cfg["patience"]:
            print(f"  early stopping: no val-F1 improvement for {cfg['patience']} epochs")
            break
    train_s = time.perf_counter() - t_start

    # ---- final evaluation with the best (val-selected) weights ------------- #
    model.load_state_dict(best_state)
    val_m, _, _ = evaluate(model, val_dl, device)
    test_m, _, _ = evaluate(model, test_dl, device)
    inf_ms = measure_inference_ms(model, test_df["abspath"].tolist(), device)
    plot_history(hist, exp_id)

    metrics = {"val_accuracy": val_m["accuracy"], "val_macro_f1": val_m["macro_f1"],
               "test_accuracy": test_m["accuracy"], "test_macro_f1": test_m["macro_f1"],
               "inference_ms": inf_ms, "best_epoch": best_epoch, "params": n_params}
    save_checkpoint(MODELS_DIR / f"{exp_id}.pth", model, exp_id, cfg, metrics)
    log_result({
        "exp_id": exp_id, "name": cfg["name"],
        "model_type": "cnn_own" if cfg["own_model"] else "cnn_pretrained_reused",
        "train_data": "+".join(sorted(sources)),
        "augmentation": cfg["augment"],
        "epochs": f"{len(hist)} (best {best_epoch})", "params": n_params,
        "train_time_s": f"{train_s:.1f}",
        "val_accuracy": f"{val_m['accuracy']:.4f}", "val_macro_f1": f"{val_m['macro_f1']:.4f}",
        "test_accuracy": f"{test_m['accuracy']:.4f}", "test_macro_f1": f"{test_m['macro_f1']:.4f}",
        "inference_ms": f"{inf_ms:.2f}", "device": str(device),
        "notes": f"lr={cfg['lr']} {cfg['optimizer']} sched={cfg['scheduler']} "
                 f"ls={cfg['label_smoothing']} wd={cfg['weight_decay']}",
    })
    return metrics


# --------------------------------------------------------------------------- #
# Selection + reporting
# --------------------------------------------------------------------------- #
def latest_results():
    import pandas as pd

    if not RESULTS_LOG.exists():
        return None
    df = pd.read_csv(RESULTS_LOG)
    return df.groupby("exp_id", as_index=False).tail(1).reset_index(drop=True)


def select_best(select_from: str) -> str:
    df = latest_results()
    if df is None:
        raise SystemExit("No results logged yet.")
    pool = df[df["model_type"] == "cnn_own"] if select_from == "own" else \
        df[df["model_type"].astype(str).str.startswith("cnn")]
    pool = pool[pool["exp_id"].apply(lambda e: (MODELS_DIR / f"{e}.pth").exists())]
    if pool.empty:
        raise SystemExit("No trained CNN checkpoints found in models/.")
    # choose on VALIDATION macro-F1; ties broken by lower latency
    pool = pool.sort_values(["val_macro_f1", "inference_ms"], ascending=[False, True])
    best = pool.iloc[0]["exp_id"]
    shutil.copy(MODELS_DIR / f"{best}.pth", BEST_MODEL_PATH)
    print(f"\n[select] winner (by val macro-F1, pool='{select_from}'): {best} -> {BEST_MODEL_PATH}")
    return best


def write_comparison_table(best_id: str) -> None:
    df = latest_results()
    order = {k: i for i, k in enumerate(
        ["E0a_majority", "E0b_random", "E1a_hog_logreg", "E1b_hog_rf"] + list(EXPERIMENTS))}
    df["_o"] = df["exp_id"].map(lambda e: order.get(e, 99))
    df = df.sort_values("_o")

    def f(x, pct=True):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "–"
        if v != v:  # NaN = not applicable (e.g. majority baseline has no latency)
            return "–"
        return f"{v * 100:.1f}%" if pct else f"{v:.1f}"

    def params(x):
        try:
            x = int(float(x))
            return f"{x / 1e6:.2f}M" if x >= 1e5 else (f"{x:,}" if x else "–")
        except (TypeError, ValueError):
            return "–"

    lines = [
        "# Experiment comparison (same frozen test.csv for every row)\n",
        "| ID | Experiment | Train data | Aug | Params | Train time (s) | Val Macro-F1 "
        "| **Test Acc** | **Test Macro-F1** | Inference (ms/img) |",
        "|---|---|---|:-:|--:|--:|--:|--:|--:|--:|",
    ]
    for _, r in df.iterrows():
        star = " ★ selected" if r["exp_id"] == best_id else ""
        lines.append(
            f"| {r['exp_id']} | {r['name']}{star} | {r['train_data']} | {r['augmentation']} "
            f"| {params(r['params'])} | {f(r['train_time_s'], False)} | {f(r['val_macro_f1'])} "
            f"| {f(r['test_accuracy'])} | {f(r['test_macro_f1'])} | {f(r['inference_ms'], False)} |")
    lines += ["",
              "* Model selection uses **validation** macro-F1 only; test numbers are reported once.",
              "* Inference = end-to-end per image (decode + resize + forward), batch size 1, "
              "device shown in results_log.csv.",
              f"* Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m src.train`."]
    out = EXPERIMENTS_DIR / "comparison_table.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"[report] -> {out}")


def confusion_report(best_id: str, args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix

    device = get_device()
    ckpt = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
    model = build_model(ckpt["arch_config"], len(CLASSES), load_pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    test_ds, _ = build_dataset(TEST_CSV)
    dl = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.workers)
    m, y_true, y_pred = evaluate(model, dl, device)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                        color="white" if cm_norm[i, j] > 0.5 else "#222")
    ax.set_title(f"{best_id} — test set (acc {m['accuracy']:.1%}, macro-F1 {m['macro_f1']:.3f})",
                 fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    fig.tight_layout()
    fig.savefig(EXPERIMENTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    report = classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                   target_names=CLASSES, zero_division=0, digits=3)
    pairs = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(len(CLASSES))
             for j in range(len(CLASSES)) if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    lines = [f"# Selected model: {best_id}\n", "## Per-class report (test set)\n",
             "```", report, "```", "", "## Most confused pairs (true → predicted)\n"]
    lines += [f"- {a} → {b}: {n} images" for n, a, b in pairs[:6]] or ["- none"]
    (EXPERIMENTS_DIR / "best_model_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)
    print(f"[report] -> {EXPERIMENTS_DIR / 'confusion_matrix.png'}, best_model_report.md")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Member 4: train & compare CNNs")
    p.add_argument("--exp", nargs="*", choices=list(EXPERIMENTS), help="experiments to run")
    p.add_argument("--all", action="store_true", help="run E2, E3, E4 (our own models)")
    p.add_argument("--with-pretrained", action="store_true", help="also run E5 (ResNet-18)")
    p.add_argument("--epochs", type=int, default=None, help="override epochs for all runs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--select-from", choices=["own", "all"], default="own",
                   help="'own' = deploy our own CNN even if ResNet scores higher")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args(argv)

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.report_only:
        to_run = list(args.exp or [])
        if args.all:
            to_run += [e for e in OWN_EXPERIMENTS if e not in to_run]
        if args.with_pretrained and "E5_resnet18_finetune" not in to_run:
            to_run.append("E5_resnet18_finetune")
        if not to_run:
            p.error("choose --all, --exp ..., or --report-only")
        for exp_id in to_run:
            run_experiment(exp_id, args)

    best = select_best(args.select_from)
    write_comparison_table(best)
    confusion_report(best, args)


if __name__ == "__main__":
    main()
