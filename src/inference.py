"""
MEMBER 5 — Production inference (NO training happens here).

    from src.inference import UzbekFoodPredictor
    predictor = UzbekFoodPredictor()                 # loads models/best_uzbek_food_model.pth
    result = predictor.predict("photo.jpg")          # or bytes / file object / PIL image
    result = predictor.predict_safe(upload_bytes)    # never raises; returns {"ok": False, "error": ...}

CLI:
    python -m src.inference path/to/img1.jpg path/to/img2.png [--json] [--gradcam out.png]

Returned dict (predict):
    {
      "ok": True,
      "top_k": [{"label": "plov", "name_en": "Plov", "name_uz": "Osh (palov)", "probability": 0.91}, ...],
      "prediction": "plov", "confidence": 0.91, "is_confident": True,
      "dish": {...nutrition_db entry for the top-1 dish...},
      "latency_ms": 23.4,          # preprocess + forward
      "model": "E4_cnn4_wide_strongaug", "device": "cpu"
    }
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from src.common import BEST_MODEL_PATH, NUTRITION_DB_PATH
from src.model import build_model, get_gradcam_layer
from src.preprocessing import get_eval_transform

MAX_FILE_BYTES = 25 * 1024 * 1024   # reject uploads > 25 MB
MIN_SIDE_PX = 32                    # reject icons / tracking pixels
CONFIDENCE_THRESHOLD = 0.45         # below this the UI says "not sure"
Image.MAX_IMAGE_PIXELS = 60_000_000  # decompression-bomb guard (~60 MP)

ImageInput = Union[str, Path, bytes, bytearray, io.IOBase, Image.Image, np.ndarray]


class InvalidImageError(ValueError):
    """Raised when the input cannot be used as an image. Message is user-friendly."""


class UzbekFoodPredictor:
    def __init__(self, checkpoint_path: Union[str, Path] = BEST_MODEL_PATH,
                 device: Optional[str] = None,
                 nutrition_path: Union[str, Path] = NUTRITION_DB_PATH):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {checkpoint_path}.\n"
                "Train first (python -m src.train --all) or copy the team's "
                "best_uzbek_food_model.pth into models/.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # weights_only=True: refuses to unpickle arbitrary Python objects (security)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.classes = list(ckpt["classes"])
        self.exp_id = ckpt.get("exp_id", "unknown")
        self.train_metrics = ckpt.get("metrics", {})
        self.arch_config = ckpt["arch_config"]
        self.model = build_model(self.arch_config, num_classes=len(self.classes),
                                 load_pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.img_size = int(ckpt.get("img_size", 224))
        self.transform = get_eval_transform(self.img_size)

        with open(nutrition_path, encoding="utf-8") as f:
            db = json.load(f)
        self.disclaimer = db.get("_meta", {}).get("disclaimer", "")
        self.nutrition = {k: v for k, v in db.items() if not k.startswith("_")}
        missing = [c for c in self.classes if c not in self.nutrition]
        if missing:
            raise ValueError(f"nutrition_db.json is missing entries for: {missing}")

    # ------------------------------------------------------------------ #
    # Input handling
    # ------------------------------------------------------------------ #
    @staticmethod
    def to_image(x: ImageInput) -> Image.Image:
        """Convert any supported input to an RGB PIL image or raise InvalidImageError."""
        try:
            if isinstance(x, Image.Image):
                img = x
            elif isinstance(x, np.ndarray):
                if x.ndim not in (2, 3):
                    raise InvalidImageError(f"Array must be HxW or HxWxC, got shape {x.shape}.")
                img = Image.fromarray(x.astype(np.uint8))
            else:
                if isinstance(x, (str, Path)):
                    p = Path(x)
                    if not p.exists():
                        raise InvalidImageError(f"File not found: {p}")
                    if p.is_dir():
                        raise InvalidImageError(f"Expected an image file, got a folder: {p}")
                    data = p.read_bytes()
                elif isinstance(x, (bytes, bytearray)):
                    data = bytes(x)
                elif hasattr(x, "read"):
                    data = x.read()
                    if hasattr(x, "seek"):
                        x.seek(0)
                else:
                    raise InvalidImageError(f"Unsupported input type: {type(x).__name__}")
                if not data:
                    raise InvalidImageError("The file is empty.")
                if len(data) > MAX_FILE_BYTES:
                    raise InvalidImageError(
                        f"File too large ({len(data) / 1e6:.1f} MB > {MAX_FILE_BYTES / 1e6:.0f} MB).")
                img = Image.open(io.BytesIO(data))
                img.load()  # full decode: catches truncated/corrupted files
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA")
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(bg, img)
            img = img.convert("RGB")
        except InvalidImageError:
            raise
        except Image.DecompressionBombError as e:
            raise InvalidImageError("Image resolution is too large.") from e
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
            raise InvalidImageError(
                "This file is not a valid image (corrupted or unsupported format). "
                "Please upload a JPG, PNG or WEBP photo.") from e
        if min(img.size) < MIN_SIDE_PX:
            raise InvalidImageError(
                f"Image is too small ({img.size[0]}x{img.size[1]}); need at least {MIN_SIDE_PX}px.")
        return img

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict(self, x: ImageInput, top_k: int = 3) -> Dict[str, Any]:
        img = self.to_image(x)
        t0 = time.perf_counter()
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        probs = F.softmax(self.model(tensor), dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000

        k = max(1, min(top_k, len(self.classes)))
        p, idx = probs.topk(k)
        top = []
        for prob, i in zip(p.tolist(), idx.tolist()):
            label = self.classes[i]
            top.append({"label": label,
                        "name_en": self.nutrition[label]["name_en"],
                        "name_uz": self.nutrition[label]["name_uz"],
                        "probability": float(prob)})
        best = top[0]
        return {
            "ok": True,
            "top_k": top,
            "prediction": best["label"],
            "confidence": best["probability"],
            "is_confident": best["probability"] >= CONFIDENCE_THRESHOLD,
            "dish": dict(self.nutrition[best["label"]], label=best["label"]),
            "all_probabilities": {c: float(v) for c, v in zip(self.classes, probs.tolist())},
            "latency_ms": round(latency_ms, 2),
            "model": self.exp_id,
            "device": str(self.device),
        }

    def predict_safe(self, x: ImageInput, top_k: int = 3) -> Dict[str, Any]:
        """Like predict() but never raises — for the UI."""
        try:
            return self.predict(x, top_k)
        except InvalidImageError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001 — last-resort guard for the live demo
            return {"ok": False, "error": f"Unexpected error: {type(e).__name__}: {e}"}

    # ------------------------------------------------------------------ #
    # Explanation: Grad-CAM (Selvaraju et al., 2017) implemented with hooks
    # ------------------------------------------------------------------ #
    def gradcam(self, x: ImageInput, class_idx: Optional[int] = None):
        """Returns (overlay PIL image, heatmap HxW in [0,1], class_idx).

        Grad-CAM: weight each channel of the last conv feature map by the
        average gradient of the class score w.r.t. that channel, sum, ReLU.
        Bright regions = pixels that pushed the model towards this dish.
        """
        img = self.to_image(x)
        layer = get_gradcam_layer(self.model)
        store = {}

        def fwd_hook(_m, _inp, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))

        handle = layer.register_forward_hook(fwd_hook)
        try:
            tensor = self.transform(img).unsqueeze(0).to(self.device).requires_grad_(True)
            with torch.enable_grad():
                logits = self.model(tensor)
                if class_idx is None:
                    class_idx = int(logits.argmax(1))
                self.model.zero_grad(set_to_none=True)
                logits[0, class_idx].backward()
        finally:
            handle.remove()

        act, grad = store["act"].detach()[0], store["grad"].detach()[0]   # (C,h,w)
        weights = grad.mean(dim=(1, 2))                                   # (C,)
        cam = F.relu((weights[:, None, None] * act).sum(0))
        cam = cam - cam.min()
        cam = (cam / cam.max()).cpu().numpy() if cam.max() > 0 else cam.cpu().numpy()

        base = img.resize((self.img_size, self.img_size))
        heat = Image.fromarray(np.uint8(cam * 255)).resize(base.size, Image.Resampling.BILINEAR)
        heat_np = np.asarray(heat, dtype=np.float32) / 255.0
        from matplotlib import colormaps

        colored = (colormaps["jet"](heat_np)[..., :3] * 255).astype(np.uint8)
        overlay = Image.blend(base, Image.fromarray(colored), alpha=0.45)
        return overlay, heat_np, class_idx


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Member 5: local inference")
    p.add_argument("images", nargs="+")
    p.add_argument("--checkpoint", default=str(BEST_MODEL_PATH))
    p.add_argument("--json", action="store_true", help="print raw JSON")
    p.add_argument("--gradcam", default=None, help="save Grad-CAM of the first image here")
    args = p.parse_args(argv)

    predictor = UzbekFoodPredictor(args.checkpoint)
    for path in args.images:
        r = predictor.predict_safe(path)
        if args.json:
            r.pop("all_probabilities", None)
            print(json.dumps({"image": path, **r}, ensure_ascii=False, indent=2))
            continue
        if not r["ok"]:
            print(f"{path}: ERROR — {r['error']}")
            continue
        d = r["dish"]
        print(f"\n{path}  ({r['latency_ms']:.1f} ms, model={r['model']})")
        for t in r["top_k"]:
            print(f"  {t['name_en']:<10} {t['probability'] * 100:5.1f}%  {'█' * int(t['probability'] * 30)}")
        if not r["is_confident"]:
            print("  (low confidence — may not be one of the 7 dishes)")
        print(f"  {d['name_uz']}: ~{d['kcal_per_100g']} kcal/100g; "
              f"ingredients: {', '.join(d['ingredients'][:5])}...")
    if args.gradcam:
        overlay, _, _ = predictor.gradcam(args.images[0])
        overlay.save(args.gradcam)
        print(f"\nGrad-CAM saved to {args.gradcam}")


if __name__ == "__main__":
    main()
