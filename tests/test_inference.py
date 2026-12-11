"""
MEMBER 5 — Unit tests for src/inference.py.   Run:  pytest -q

The tests build a tiny randomly-initialised checkpoint in a temp folder, so
they run in seconds and do NOT need the trained model or the dataset.
"""
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.common import CLASSES, NUTRITION_DB_PATH
from src.inference import InvalidImageError, UzbekFoodPredictor
from src.model import ARCHS, build_model


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    arch = ARCHS["uzbekfoodnet_2block"]
    model = build_model(arch, num_classes=len(CLASSES))
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pth"
    torch.save({"state_dict": model.state_dict(), "arch_config": dict(arch),
                "classes": CLASSES, "img_size": 224, "exp_id": "test_tiny",
                "metrics": {"test_accuracy": 0.0}}, path)
    return path


@pytest.fixture(scope="module")
def predictor(checkpoint) -> UzbekFoodPredictor:
    return UzbekFoodPredictor(checkpoint, device="cpu")


def _jpeg_bytes(size=(300, 240), color=(200, 140, 60), mode="RGB", fmt="JPEG") -> bytes:
    rng = np.random.default_rng(0)
    arr = np.clip(np.array(color) + rng.normal(0, 20, (size[1], size[0], 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------- happy paths
def test_predict_returns_sorted_top3(predictor):
    r = predictor.predict(_jpeg_bytes())
    assert r["ok"] is True
    assert len(r["top_k"]) == 3
    probs = [t["probability"] for t in r["top_k"]]
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert sum(probs) <= 1.0 + 1e-5
    assert r["prediction"] == r["top_k"][0]["label"] in CLASSES
    assert abs(sum(r["all_probabilities"].values()) - 1.0) < 1e-4


def test_result_contains_nutrition_and_latency(predictor):
    r = predictor.predict(_jpeg_bytes())
    dish = r["dish"]
    for key in ("name_en", "name_uz", "ingredients", "kcal_per_100g", "description_en"):
        assert key in dish
    assert r["latency_ms"] > 0
    assert r["model"] == "test_tiny"


@pytest.mark.parametrize("mode,fmt", [("RGB", "PNG"), ("RGBA", "PNG"), ("L", "JPEG"),
                                      ("P", "PNG"), ("RGB", "WEBP")])
def test_handles_formats_and_color_modes(predictor, mode, fmt):
    r = predictor.predict(_jpeg_bytes(mode=mode, fmt=fmt))
    assert r["ok"]


def test_accepts_path_fileobj_pil_and_numpy(predictor, tmp_path):
    data = _jpeg_bytes()
    p = tmp_path / "dish.jpg"
    p.write_bytes(data)
    for x in (str(p), p, io.BytesIO(data), Image.open(io.BytesIO(data)),
              np.zeros((100, 120, 3), dtype=np.uint8)):
        assert predictor.predict(x)["ok"]


def test_deterministic(predictor):
    data = _jpeg_bytes()
    a, b = predictor.predict(data), predictor.predict(data)
    assert a["all_probabilities"] == b["all_probabilities"]


def test_top_k_is_clamped(predictor):
    assert len(predictor.predict(_jpeg_bytes(), top_k=100)["top_k"]) == len(CLASSES)
    assert len(predictor.predict(_jpeg_bytes(), top_k=0)["top_k"]) == 1


# ---------------------------------------------------------------- bad inputs
@pytest.mark.parametrize("bad", [
    b"",                                   # empty
    b"this is definitely not an image",    # text
    b"\xff\xd8\xff\xe0" + b"\x00" * 50,    # JPEG header then garbage
    b"%PDF-1.4 fake pdf",                  # other file type
])
def test_invalid_bytes_raise_friendly_error(predictor, bad):
    with pytest.raises(InvalidImageError):
        predictor.predict(bad)


def test_truncated_jpeg(predictor):
    data = _jpeg_bytes(size=(400, 400))
    with pytest.raises(InvalidImageError):
        predictor.predict(data[: len(data) // 3])


def test_missing_file_and_directory(predictor, tmp_path):
    with pytest.raises(InvalidImageError):
        predictor.predict(tmp_path / "nope.jpg")
    with pytest.raises(InvalidImageError):
        predictor.predict(tmp_path)


def test_too_small_image(predictor):
    with pytest.raises(InvalidImageError):
        predictor.predict(_jpeg_bytes(size=(10, 10)))


def test_unsupported_type(predictor):
    with pytest.raises(InvalidImageError):
        predictor.predict(12345)


def test_predict_safe_never_raises(predictor):
    r = predictor.predict_safe(b"garbage")
    assert r["ok"] is False and "valid image" in r["error"]


# ---------------------------------------------------------------- loading & data
def test_missing_checkpoint_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train first"):
        UzbekFoodPredictor(tmp_path / "missing.pth")


def test_nutrition_db_covers_all_classes():
    db = json.loads(Path(NUTRITION_DB_PATH).read_text(encoding="utf-8"))
    for c in CLASSES:
        assert c in db, f"missing {c}"
        assert db[c]["kcal_per_100g"] > 0
        assert len(db[c]["ingredients"]) >= 3


def test_gradcam_shape(predictor):
    overlay, heat, idx = predictor.gradcam(_jpeg_bytes())
    assert overlay.size == (224, 224)
    assert heat.shape == (224, 224)
    assert 0.0 <= heat.min() and heat.max() <= 1.0
    assert 0 <= idx < len(CLASSES)
