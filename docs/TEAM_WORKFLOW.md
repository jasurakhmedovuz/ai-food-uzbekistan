# Team workflow — 6 members, 1 repository, 1 day

## Ownership

| Member | Files you own (you commit these) | You hand off to | Must be able to explain |
|---|---|---|---|
| **M1 Data** | `src/data_collection.py`, `data/splits/*.csv`, `data/splits/dataset_stats.*` | M2 (raw images), everyone (split CSVs) | CAFD and how we mapped its sub-classes into 7 dishes, stratified split, why we split *after* dedup, leakage guards, balancing cap |
| **M2 Preprocessing** | `src/preprocessing.py`, `docs/figures/before_vs_after.png`, `data/processed/cleaning_report.json` | M1 (clean manifest), M3/M4 (Dataset + transforms) | dHash, Hamming distance, why augment only train, normalisation |
| **M3 Baselines** | `src/baseline.py`, baseline rows in `experiments/results_log.csv` | M4 (numbers to beat) | HOG, colour histograms, accuracy vs macro-F1, chance level |
| **M4 Model & training** | `src/model.py`, `src/train.py`, `experiments/*`, `models/best_uzbek_food_model.pth` | M5/M6 (weights) | Architecture, BatchNorm, GAP, cross-entropy, OneCycle, early stopping, overfitting |
| **M5 Inference** | `src/inference.py`, `src/nutrition_db.json`, `tests/test_inference.py` | M6 (predictor API) | Softmax, top-k, latency, input validation, Grad-CAM, unit tests |
| **M6 App & docs** | `app.py`, `README.md`, `docs/`, slides | — | Demo flow, caching, the "built vs reused" table, limitations |

`src/common.py` is shared. Change it only through a PR approved by M4, because a changed class
order or seed changes every result.

## Git setup (each member, once)

```bash
git clone https://github.com/jasurakhmedovuz/ai-food-uzbekistan.git && cd ai-food-uzbekistan
git config user.name "Your Name"; git config user.email "you@example.com"   # your OWN GitHub email
git checkout -b m1-data          # m2-preprocessing, m3-baselines, m4-model, m5-inference, m6-app
```

## Daily loop

```bash
git pull origin main             # get teammates' merged work
git merge main                   # (on your branch) keep it up to date
# ... edit ONLY your files ...
git add src/data_collection.py data/splits/
git commit -m "feat(data): add alias mapping for 'osh' and 'palov'"
git push -u origin m1-data
# open a Pull Request on GitHub -> one teammate reviews -> merge into main
```

Commit message prefixes: `feat(...)`, `fix(...)`, `exp(...)` (new experiment results), `docs(...)`, `test(...)`.
Make small, frequent commits. The professor will read the history.

## Dependency order (critical path)

```
M1 download-cafd ──► M1 collect ──► M2 clean ──► M1 split
     ──┬─► M3 baselines ──┐
       ├─► M4 train ──────┼─► M4 select best ──► M5 tests ──► M6 demo
       └─► M2 visualize   │
M5 nutrition_db + tests (start NOW with the fixture model) ─┘
M6 app (start NOW using scripts/smoke_test.py outputs)
```

Practical shortcut: **M4 runs the whole pipeline in one Colab notebook**
(`notebooks/colab_full_pipeline.ipynb`) while the others work in parallel. Then each owner
commits the outputs of *their* step from their own account: M1 the split CSVs and stats, M2 the
figure and cleaning report, M3 the baseline rows, M4 the model and experiment files.

## Suggested plan (from now)

| Time | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| H0–H1 | Everyone: clone, `pip install -r requirements.txt`, run `python scripts/smoke_test.py` | | | | | |
| H1–H2 | Push repo; start Colab notebook with M4 | Read preprocessing code; prepare cleaning slide | Read baseline code; prepare "HOG/colour" slide | Run Colab notebook | Check nutrition DB numbers & Uzbek text | Slides skeleton |
| H2–H4 | Dataset slide (CAFD mapping table, stats) | Cleaning slide (report + before/after figure) | Baseline slide | Training runs (~1 h) | Run `pytest` on real model | Build demo with real model |
| H4–H6 | Everyone: copy final numbers from `experiments/comparison_table.md` into slides; each member commits their files | | | | | |
| H6–H8 | Rehearse the demo twice; practise the Q&A | | | | | |
| rest | Sleep | | | | | |

## Before the demo

- [ ] `main` branch contains `models/best_uzbek_food_model.pth`, `data/splits/*.csv`, `experiments/*`
- [ ] `pytest` green on the demo laptop
- [ ] `streamlit run app.py` starts without internet
- [ ] Every member has ≥ 3 commits under their own GitHub account
