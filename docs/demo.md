# Demo app (Member 6)

**Code:** `app.py`. Run it with `streamlit run app.py`.

## How the app works
1. **Load the model once.** `@st.cache_resource` loads `models/best_uzbek_food_model.pth`
   on the first run and keeps it in memory, so every prediction after that is instant.
   No training happens in the app, and it works **without internet**.
2. **Choose a photo** in the **Predict** tab: upload your own photo (jpg, png, webp, bmp), or
   pick a random image from the held-out test set, optionally from a chosen dish.
3. **See the result:** the dish name in English and Uzbek, a confidence score, the top-3
   predictions as bars, ingredients and an approximate calorie estimate. If confidence is
   below 45%, the app says it is not sure.
4. **Grad-CAM** (switch in the sidebar) shows a heatmap of where the model looked.
5. **Experiments** tab: the comparison table of all models, the confusion matrix, training
   curves and the before/after preprocessing figure.
6. **About & disclosure** tab: how it works, what we built and what we reused.

## What we built vs. what we reused
| Built by us | Reused |
|---|---|
| Mapping CAFD's sub-classes into 7 dishes, balancing, split with leakage checks | Central Asian Food Dataset (ISSAI, CC BY-NC 4.0) |
| Cleaning and our own NumPy dHash duplicate detection | Pillow |
| HSV + HOG feature design for baselines | scikit-learn, scikit-image |
| UzbekFoodNet architecture, trained from random weights | PyTorch layers |
| Training loop, class weighting, early stopping, model selection | PyTorch optimisers |
| Grad-CAM with hooks | Method from Selvaraju et al. (2017) |
| Predictor, input validation, 22 tests | pytest |
| Nutrition texts (English/Uzbek) | General nutrition references |
| This Streamlit app | Streamlit |

We also used an AI assistant to help scaffold the code; each member reviewed, ran and
modified their own module.

## Limitations
- **Only 7 dishes.** Any other food is still forced into one of the 7 (the low-confidence
  warning helps here).
- **Similar-looking dishes** are the hardest. The most common mistakes are
  shashlik → lagman (10 test images) and lagman → plov (10 test images).
- **Calories are rough estimates** from typical recipes, not measured for your portion.
- **One data source.** All images come from CAFD, so photos taken in very different
  conditions may be recognised less reliably.
- **84.0% accuracy:** about 1 in 6 test photos is still classified wrongly.

## Demo plan
1. Start the app **before** the presentation.
2. An easy example: a clear photo of plov.
3. A hard example: manti vs. samsa.
4. A non-food photo, to show the "not sure" warning.
5. Show Grad-CAM and the Experiments tab.
6. Backup if the app fails: `python -m src.inference photo.jpg --gradcam cam.png`
