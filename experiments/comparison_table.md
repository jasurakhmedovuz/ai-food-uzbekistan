# Experiment comparison (same frozen test.csv for every row)

| ID | Experiment | Train data | Aug | Params | Train time (s) | Val Macro-F1 | **Test Acc** | **Test Macro-F1** | Inference (ms/img) |
|---|---|---|:-:|--:|--:|--:|--:|--:|--:|
| E0a_majority | Majority class | all train | none | – | – | 4.2% | 17.2% | 4.2% | – |
| E0b_random | Random (class prior) | all train | none | – | – | 13.5% | 14.7% | 14.5% | – |
| E1a_hog_logreg | HSV-hist + HOG + LogisticRegression | all train | none | – | 11.0 | 72.6% | 67.2% | 66.8% | 9.3 |
| E1b_hog_rf | HSV-hist + HOG + RandomForest | all train | none | – | 33.1 | 75.9% | 74.4% | 74.9% | 93.4 |
| E2_cnn2_noaug | Custom 2-block CNN, no augmentation | cafd | none | 79,655 | 161.6 | 77.2% | 78.6% | 78.5% | 6.1 |
| E3_cnn4_aug_sched | UzbekFoodNet 4-block + augmentation + OneCycle LR ★ selected | cafd | standard | 1.22M | 857.4 | 86.7% | 84.0% | 84.6% | 5.2 |

* Model selection uses **validation** macro-F1 only; test numbers are reported once.
* Inference = end-to-end per image (decode + resize + forward), batch size 1, device shown in results_log.csv.
* Generated 2026-12-11 17:46 by `python -m src.train`.
