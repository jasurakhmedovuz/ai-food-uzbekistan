Inference and tests (Member 5)
Code: src/inference.py, src/nutrition_db.json, tests/test_inference.py
No training happens here. The predictor loads the saved model once and then classifies photos.
From photo to answer
Validate the input: accepts a file path, bytes, file object, PIL image or NumPy array.
Empty files, files over 25 MB, non-images, truncated JPEGs and huge images (over about
60 megapixels, a "decompression bomb" guard) are rejected with a clear error message.
Preprocess with exactly the same function as training: RGB → resize → 224×224 → normalise.
Forward pass through UzbekFoodNet, which gives 7 raw scores (logits), one per dish.
Softmax turns the 7 scores into probabilities between 0 and 1 that add up to 1.
Top-3: we return the three most likely dishes with their probabilities, sorted.
Nutrition: the top dish is looked up in nutrition_db.json (English/Uzbek name,
ingredients, approximate kcal per 100 g).
Latency is measured (about 4 ms per image on a GPU for E3).
Confidence threshold
If the top probability is below 0.45, the result is marked is_confident: False and the
app shows "not sure". This matters for photos that are not one of our 7 dishes (for example a
pizza or a cat): the model must still pick one of the 7, but the low probability shows it is
a guess, and the app says so honestly.
Grad-CAM
Grad-CAM shows where the model looked. We record the last convolutional layer's output and
its gradients (with PyTorch hooks), weight the feature maps by the gradients, and draw the
result as a heatmap over the photo. A good model highlights the food, not the plate or table.
The 22 unit tests (pytest)
15 test functions; two of them run with several inputs (5 image formats and 4 kinds of broken
file), which gives 22 tests in total. They check:
the top-3 is sorted and the probabilities add up correctly;
the result contains nutrition info and latency;
PNG, JPEG and WEBP files in RGB, RGBA, grayscale and palette modes all work;
path, file object, PIL image and NumPy array inputs all work;
the same image always gives the same answer (deterministic);
top_k larger than the number of classes is handled;
invalid bytes, truncated JPEGs, missing files, folders, too-small images and unsupported
types give friendly errors;
predict_safe never crashes the app;
a missing model file gives a helpful error message;
the nutrition database covers all 7 classes;
Grad-CAM returns a heatmap of the right size.
The tests build a tiny randomly-initialised model in a temporary folder, so they run in a few
seconds and do not need the trained model or the dataset. All 22 pass.
