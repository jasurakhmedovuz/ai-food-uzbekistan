"""
MEMBER 6 — Local Streamlit demo.      Run:  streamlit run app.py

Loads the saved weights once (cached) — there is NO training in the demo.
"""
from __future__ import annotations

import random

import pandas as pd
import streamlit as st

from src.common import (BEST_MODEL_PATH, CLASSES, DOCS_DIR, EXPERIMENTS_DIR, SPLITS_DIR,
                        TEST_CSV, WORKDIR)
from src.inference import CONFIDENCE_THRESHOLD, UzbekFoodPredictor

st.set_page_config(page_title="Uzbek Food AI", page_icon="🍲", layout="wide")

ACCENT = "#1F6F8B"
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1200px;}
  .bar-row {display:flex; align-items:center; gap:.6rem; margin:.35rem 0;}
  .bar-label {width:150px; font-weight:600;}
  .bar-track {flex:1; background:#E9EEF2; border-radius:6px; height:22px; overflow:hidden;}
  .bar-fill {height:100%; border-radius:6px;}
  .bar-val {width:64px; text-align:right; font-variant-numeric: tabular-nums;}
  .dish-title {font-size:2rem; font-weight:700; margin-bottom:0;}
  .dish-sub {color:#5b6770; margin-top:0;}
  .chip {display:inline-block; padding:2px 10px; margin:2px 4px 2px 0; border-radius:999px;
          background:#EEF4F7; border:1px solid #D5E2E9; font-size:.85rem;}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model weights…")
def load_predictor():
    return UzbekFoodPredictor(BEST_MODEL_PATH)


@st.cache_data
def load_test_samples():
    if not TEST_CSV.exists():
        return None
    df = pd.read_csv(TEST_CSV)
    df["abspath"] = df["filepath"].apply(lambda p: str(WORKDIR / p))
    return df


def show_image(container, img, caption=None):
    """Full-width image on both old and new Streamlit versions."""
    try:
        container.image(img, caption=caption, width="stretch")      # Streamlit >= 1.46
    except (TypeError, Exception):  # noqa: BLE001
        container.image(img, caption=caption, use_container_width=True)


def prob_bars(top_k):
    colors = [ACCENT, "#7FA7B8", "#B9CDD6"]
    html = ""
    for i, t in enumerate(top_k):
        pct = t["probability"] * 100
        html += (f'<div class="bar-row"><div class="bar-label">{t["name_en"]}'
                 f'<br><span style="font-weight:400;color:#6b7780;font-size:.8rem">{t["name_uz"]}</span></div>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;'
                 f'background:{colors[min(i, 2)]}"></div></div>'
                 f'<div class="bar-val">{pct:.1f}%</div></div>')
    st.markdown(html, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
st.title("🍲 Uzbek Food AI")
st.caption("Recognises 7 traditional Uzbek dishes from a photo with **UzbekFoodNet**, "
           "a CNN we designed and trained from scratch.")

try:
    predictor = load_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.code("python -m src.train --all", language="bash")
    st.stop()

with st.sidebar:
    st.header("Model")
    m = predictor.train_metrics
    st.markdown(f"**Experiment:** `{predictor.exp_id}`  \n**Device:** `{predictor.device}`")
    if m:
        c1, c2 = st.columns(2)
        c1.metric("Test accuracy", f"{m.get('test_accuracy', 0) * 100:.1f}%")
        c2.metric("Test macro-F1", f"{m.get('test_macro_f1', 0):.3f}")
        if "params" in m:
            st.caption(f"{int(m['params']):,} parameters · best epoch {m.get('best_epoch', '?')}")
    st.divider()
    threshold = st.slider("'Not sure' threshold", 0.0, 1.0, CONFIDENCE_THRESHOLD, 0.05,
                          help="If the top probability is below this, the app warns that the "
                               "photo may not be one of the 7 dishes.")
    show_cam = st.toggle("Show Grad-CAM explanation", value=True)
    st.divider()
    st.caption("Classes: " + ", ".join(CLASSES))

tab_pred, tab_exp, tab_about = st.tabs(["🔍 Predict", "📊 Experiments", "ℹ️ About & disclosure"])

# ----------------------------------------------------------------- Predict tab
with tab_pred:
    src_col, _ = st.columns([3, 1])
    with src_col:
        mode = st.radio("Image source", ["Upload a photo", "Pick a test-set image"],
                        horizontal=True, label_visibility="collapsed")
    image_input, true_label = None, None

    if mode == "Upload a photo":
        up = st.file_uploader("Upload a dish photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
        if up is not None:
            image_input = up.getvalue()
    else:
        samples = load_test_samples()
        if samples is None or samples.empty:
            st.info("No test.csv found — run the data pipeline first, or upload a photo.")
        else:
            c1, c2 = st.columns([2, 1])
            cls = c1.selectbox("Dish class (from the held-out test set)", ["(random)"] + CLASSES)
            if c2.button("🎲 New sample") or "sample_path" not in st.session_state \
                    or st.session_state.get("sample_cls") != cls:
                pool = samples if cls == "(random)" else samples[samples["label"] == cls]
                if not pool.empty:
                    row = pool.iloc[random.randrange(len(pool))]
                    st.session_state.sample_path = row["abspath"]
                    st.session_state.sample_label = row["label"]
                    st.session_state.sample_cls = cls
            if "sample_path" in st.session_state:
                image_input = st.session_state.sample_path
                true_label = st.session_state.sample_label

    if image_input is not None:
        result = predictor.predict_safe(image_input)
        if not result["ok"]:
            st.error(f"⚠️ {result['error']}")
        else:
            left, right = st.columns([1, 1.25], gap="large")
            with left:
                img = predictor.to_image(image_input)
                if show_cam:
                    overlay, _, _ = predictor.gradcam(img)
                    a, b = st.columns(2)
                    show_image(a, img, "Input")
                    show_image(b, overlay, "Grad-CAM: where the model looked")
                else:
                    show_image(st, img)
                if true_label:
                    ok = true_label == result["prediction"]
                    st.markdown(f"Ground truth: **{true_label}** {'✅' if ok else '❌'}")

            with right:
                dish = result["dish"]
                st.markdown(f'<p class="dish-title">{dish["name_en"]}</p>'
                            f'<p class="dish-sub">{dish["name_uz"]} · '
                            f'{result["confidence"] * 100:.1f}% confidence · '
                            f'{result["latency_ms"]:.0f} ms</p>', unsafe_allow_html=True)
                if result["confidence"] < threshold:
                    st.warning("Low confidence — this may not be one of the 7 dishes, or the "
                               "photo is unclear. Check the top-3 below.")
                prob_bars(result["top_k"])

                st.markdown("##### About the dish")
                st.write(dish["description_en"])
                st.caption(f"🇺🇿 {dish['description_uz']}")
                st.markdown("".join(f'<span class="chip">{i}</span>' for i in dish["ingredients"]),
                            unsafe_allow_html=True)

                st.markdown("##### Estimated nutrition")
                grams = st.slider("Portion (g)", 50, 800, int(dish["typical_serving_g"]), 25)
                k = grams / 100
                n1, n2, n3, n4 = st.columns(4)
                n1.metric("Calories", f"{dish['kcal_per_100g'] * k:.0f} kcal",
                          f"{dish['kcal_per_100g']} / 100 g", delta_color="off")
                n2.metric("Protein", f"{dish['protein_g'] * k:.0f} g")
                n3.metric("Fat", f"{dish['fat_g'] * k:.0f} g")
                n4.metric("Carbs", f"{dish['carbs_g'] * k:.0f} g")
                st.caption(predictor.disclaimer)
    else:
        st.info("Upload a photo of plov, samsa, lagman, shashlik, manti, shurpa "
                "or achichuk — or pick an image from the test set.")

# ------------------------------------------------------------- Experiments tab
with tab_exp:
    table = EXPERIMENTS_DIR / "comparison_table.md"
    if table.exists():
        st.markdown(table.read_text(encoding="utf-8"))
    else:
        st.info("No experiments yet — run `python -m src.baseline` and `python -m src.train --all`.")
    c1, c2 = st.columns(2)
    cm = EXPERIMENTS_DIR / "confusion_matrix.png"
    if cm.exists():
        c1.image(str(cm), caption="Confusion matrix of the selected model (test set)")
    dist = SPLITS_DIR / "class_distribution.png"
    if dist.exists():
        c2.image(str(dist), caption="Dataset: images per class and split")
    curves = sorted(EXPERIMENTS_DIR.glob("E*_curves.png"))
    if curves:
        st.markdown("##### Training curves")
        cols = st.columns(2)
        for i, c in enumerate(curves):
            cols[i % 2].image(str(c), caption=c.stem.replace("_curves", ""))
    ba = DOCS_DIR / "figures" / "before_vs_after.png"
    if ba.exists():
        st.markdown("##### Preprocessing & augmentation")
        st.image(str(ba))

# ---------------------------------------------------------------- About tab
with tab_about:
    st.markdown("""
**How it works.** The photo is decoded, converted to RGB, resized to 224×224 and normalised —
exactly the same preprocessing used in training (`src/preprocessing.py`). Our CNN
(`UzbekFoodNet`: stride-2 stem, 4 convolutional blocks with BatchNorm/ReLU/MaxPool/Dropout,
global average pooling and a small classifier head) outputs 7 scores; softmax turns them into
probabilities. Grad-CAM highlights the image regions that pushed the model towards the
predicted dish.

**Built by us:** data collection & cleaning scripts, duplicate detection (dHash), the split,
the CNN architecture, training loop & experiments, Grad-CAM, inference module, nutrition
database text, this app.

**Reused:** PyTorch/torchvision, scikit-learn, scikit-image (HOG), Pillow, Streamlit,
matplotlib; public/web food images (see README for sources & licences); optionally
ImageNet-pretrained ResNet-18 weights for the reference experiment E5 only.

**Limitations.** 7 classes only; visually similar dishes (e.g. manti vs samsa, lagman vs
shurpa) are the hardest to separate; calories are rough estimates from typical recipes, not measured for your portion.
""")
