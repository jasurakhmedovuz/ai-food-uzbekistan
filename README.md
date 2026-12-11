# 🍲 Uzbek Food AI

Recognises **7 traditional Uzbek dishes** from a photo (Plov, Samsa, Lagman, Shashlik,
Manti, Shurpa, Achichuk) and returns the dish name, a confidence score, the top‑3
predictions, ingredients and estimated calories. The core model, **UzbekFoodNet**, is a CNN we
designed and **trained from scratch** in PyTorch, and we compare it against baselines on one
frozen test split.

> University AI project · team of 6 · local demo with `streamlit run app.py` (no training during the demo)

---

## 1. Quick start (demo machine)

```bash
git clone https://github.com/jasurakhmedovuz/ai-food-uzbekistan.git
cd ai-food-uzbekistan/:
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # needs models/best_uzbek_food_model.pth (committed to the repo)
```

Open http://localhost:8501, upload a photo or pick a test-set image.

**Check that everything works on your laptop (about 2 min, synthetic images):**

```bash
python scripts/smoke_test.py
```

## 2. Data

We use the public **Central Asian Food Dataset (CAFD)** from ISSAI, Nazarbayev University. It
has 16,499 images in 42 classes. We keep only our 7 dishes and **merge CAFD's sub-types** into
them. For example, `shashlik_beef`, `shashlik_chicken`, `shashlik_minced_meat` → `shashlik`;
`lagman_fried`, `lagman_without_soup` → `lagman`; `manty` → `manti`; `sorpa` → `shurpa`. The
download prints the exact mapping that was applied.

Choosing these 7 dishes out of 42, merging the sub-types and re-balancing the classes is our
"dataset collection/extension" work. The other 35 CAFD classes are ignored.

We ignore CAFD's own train/val/test split. We merge everything, remove duplicates, then make
our own 70/15/15 split, so the duplicate check covers the whole dataset.

## 3. Full pipeline (reproduces every number in the report)

**Easiest: open [`notebooks/colab_full_pipeline.ipynb`](notebooks/colab_full_pipeline.ipynb)
in Google Colab with a T4 GPU and run every cell (about 1 h).** The same commands also run on a laptop:

| Step | Command | Owner | Output |
|---|---|---|---|
| 1 | `python -m src.data_collection download-cafd` | M1 | `data/sources/cafd/<class>/` + mapping summary |
| 2 | `python -m src.data_collection collect` | M1 | `data/raw/<class>/` + `collection_log.csv` |
| 3 | `python -m src.preprocessing clean` | M2 | `data/processed/` + `clean_manifest.csv`, `cleaning_report.json` |
| 4 | `python -m src.data_collection split` | M1 | `data/splits/{train,val,test}.csv`, `dataset_stats.*`, `class_distribution.png` |
| 5 | `python -m src.preprocessing visualize` | M2 | `docs/figures/before_vs_after.png` |
| 6 | `python -m src.baseline` | M3 | rows E0a, E0b, E1a, E1b in `experiments/results_log.csv` |
| 7 | `python -m src.train --all` (`--with-pretrained` adds E5) | M4 | `models/*.pth`, `comparison_table.md`, `confusion_matrix.png`, curves |
| 8 | `pytest` | M5 | unit tests for inference |
| 9 | `streamlit run app.py` | M6 | live demo |

If CAFD can't be downloaded through `datasets`, download it manually from Hugging Face or
GitHub, unzip it, and run `python -m src.data_collection import-folder path/to/unzipped`.

Rule: **step 4 runs once**. After that, `data/splits/*.csv` is committed and **nobody changes it.**
Every experiment is evaluated on that one `test.csv`.

`split` balances the classes by capping each one at `min(3 × smallest class, 600)` images. Any
imbalance that remains is handled by class-weighted loss.

## 4. Experiments

| ID | What | Why it is in the study |
|---|---|---|
| E0a / E0b | Majority class / random with class prior | Chance level (~14 % for 7 balanced classes) |
| E1a / E1b | HSV colour histogram + HOG → Logistic Regression / Random Forest | Shows whether a CNN beats hand-crafted colour and shape features |
| E2 | Custom 2-block CNN, no augmentation, Adam | The simplest CNN we could build, as a reference point |
| E3 | **UzbekFoodNet** 4 blocks + standard augmentation + AdamW + OneCycle LR + label smoothing | The improved architecture and training recipe |
| E4 | **UzbekFoodNet-Wide** (1.5× channels) + strong augmentation (incl. RandomErasing) + more weight decay + longer training | More capacity *plus* more regularisation, aimed at similar-looking dishes |
| E5 (opt.) | ResNet-18 ImageNet fine-tune | **Reused weights**, an upper-bound reference only. Never deployed by default |

* Every row is evaluated on the **same `data/splits/test.csv`**.
* The best epoch and the winning experiment are chosen on **validation macro-F1**. The test
  set is never used to make a decision.
* `train.py --select-from own` (the default) deploys the best of *our own* CNNs (E2–E4).
* Whichever model wins is the one that gets deployed. If a simpler model wins, report that
  honestly; it's a valid result and easy to defend.

**Results:** after training, the table is generated in
[`experiments/comparison_table.md`](experiments/comparison_table.md). The confusion matrix is in
[`experiments/confusion_matrix.png`](experiments/confusion_matrix.png) and the per-class report
in [`experiments/best_model_report.md`](experiments/best_model_report.md). Do not type numbers
into the slides by hand; copy them from these files.

## 5. Repository layout and ownership

```
 ai-food-uzbekistan/:/
├── src/
│   ├── common.py            shared: paths, class list, seed, metrics, logging   (all, via PR)
│   ├── data_collection.py   Member 1 — download-cafd / collect / split / stats
│   ├── preprocessing.py     Member 2 — clean, dHash dedup, transforms, Dataset, figure
│   ├── baseline.py          Member 3 — majority, random, HOG+colour LR/RF
│   ├── model.py             Member 4 — UzbekFoodNet architecture
│   ├── train.py             Member 4 — training loop, experiments, selection, reports
│   ├── inference.py         Member 5 — predictor, input validation, Grad-CAM, CLI
│   └── nutrition_db.json    Member 5 — dish info, ingredients, kcal
├── tests/test_inference.py  Member 5 — 22 unit tests (pytest)
├── app.py                   Member 6 — Streamlit UI
├── docs/                    Member 6 — team workflow, disclosure, figures
├── notebooks/colab_full_pipeline.ipynb   whole pipeline on a free Colab GPU
├── scripts/smoke_test.py    anyone — end-to-end check on synthetic data
├── data/                    images (git-ignored), splits CSVs (committed)
├── models/                  best_uzbek_food_model.pth (committed, ~5 MB)
└── experiments/             results_log.csv, comparison_table.md, plots (committed)
```

See [`docs/TEAM_WORKFLOW.md`](docs/TEAM_WORKFLOW.md) for the Git workflow (one branch per
member, Pull Requests, commit message format).

## 6. What we built vs. what we reused (honest disclosure)

| Component | Built by us | Reused |
|---|---|---|
| Dataset | Import + **mapping of CAFD sub-classes into our 7 dishes**, class balancing, stratified split, leakage checks | **Central Asian Food Dataset** (Karabay, Bolatov, Varol & Chan, *Nutrients* 15(7):1728, 2023; ISSAI, Nazarbayev University; Hugging Face `issai/Central_Asian_Food_Dataset`, licence CC BY-NC 4.0, non-commercial academic use) |
| Cleaning | Corrupt/tiny/blank filter, MD5 + **dHash near-duplicate detection (own NumPy implementation)**, resizing | Pillow for decoding |
| Augmentation | Choice and tuning of augmentations for food photos | `torchvision.transforms` |
| Baselines | Feature design (HSV hist + HOG), evaluation | scikit-learn (LR, RF), scikit-image (`hog`) |
| Model | **UzbekFoodNet architecture**, init, regularisation choices, trained from random weights | PyTorch layers (`Conv2d`, `BatchNorm2d`, …) |
| Training | Training loop, class weighting, early stopping, LR schedule choice, experiment logging, model selection | PyTorch optimisers/schedulers |
| Explanation | Grad-CAM implemented with forward/backward hooks | Method from Selvaraju et al. (2017) |
| Inference | Predictor, input validation, latency measurement, CLI, 22 unit tests | pytest |
| Nutrition | Dish texts in English/Uzbek, ingredients, per-100g estimates | General nutrition references (rough estimates) |
| UI | Streamlit app, layout, nutrition calculator | Streamlit |
| Optional E5 | Fine-tuning code | **ImageNet-pretrained ResNet-18 weights (torchvision)** |
| AI assistance | — | We used an AI assistant to help scaffold the code; every member reviewed, ran and modified their module. (Keep or edit this line to match your course policy.) |

## 7. Live-demo checklist

1. `git pull` and check that `models/best_uzbek_food_model.pth` exists.
2. `pytest`: all tests should pass.
3. `streamlit run app.py` **before** the presentation starts. The model is cached after the first load.
4. Keep 3–4 photos from the internet on the desktop that are **not in the dataset** (one easy, one hard one like manti vs samsa, one non-food to show the low-confidence warning). Try them before the demo.
5. Fallback if the UI fails: `python -m src.inference path/to/photo.jpg --gradcam cam.png`.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `DataLoader` hangs on Windows | `python -m src.train --all --workers 0` |
| Training too slow on CPU | Use `notebooks/colab_full_pipeline.ipynb` on a Colab T4 GPU |
| `download-cafd` fails | Download CAFD manually (Hugging Face / GitHub `IS2AI`), unzip, then `import-folder <path>` |
| `FileNotFoundError: Model weights not found` | Run step 6, or copy the team's `best_uzbek_food_model.pth` into `models/` |
| E5 cannot download ResNet weights | It needs internet once. Skip it: it is optional |
| A class has < 7 images | `split` stops. Collect more images for that class |
