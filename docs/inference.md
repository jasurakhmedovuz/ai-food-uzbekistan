# Inference and Tests (Member 5)

**Files:** `src/inference.py`, `src/nutrition_db.json`, `tests/test_inference.py`

My part of the project is responsible for making predictions with the trained model. No training happens here. The predictor loads the saved model and uses it to recognize food from uploaded photos.

## From Photo to Answer

The prediction process has several steps:

1. **Validate the input:** The system accepts different input types, including file paths, bytes, file objects, PIL images, and NumPy arrays.

2. **Check the image:** Empty files, files larger than 25 MB, unsupported or corrupted images, truncated JPEGs, and extremely large images (over approximately 60 megapixels) are rejected with clear error messages.

3. **Preprocess the image:** The image is converted to RGB, resized to 224 × 224 pixels, and normalized using the same preprocessing approach as during training.

4. **Make a prediction:** The image passes through UzbekFoodNet, which produces seven raw scores (logits), one for each dish.

5. **Apply Softmax:** Softmax converts these scores into probabilities between 0 and 1. All seven probabilities add up to 1.

6. **Return the Top-3:** Instead of showing only one result, the system returns the three most likely dishes, sorted by probability.

7. **Show nutrition information:** The predicted dish is matched with an entry in `nutrition_db.json`, which contains its English and Uzbek names, ingredients, and approximate calories per 100 grams.

The system also measures prediction time. In our GPU testing environment, inference takes approximately 4 ms per image.

## Confidence Threshold

Sometimes users may upload photos that do not contain any of our seven dishes, such as a pizza or a cat. Since the model only knows seven classes, it will still choose one of them.

To handle this situation, we use a confidence threshold of **0.45 (45%)**. If the highest probability is below this value, the result is marked as `is_confident: False`, and the app displays a "not sure" message.

This does not guarantee that predictions above 45% are correct, but it helps us communicate uncertain results more honestly.

## Grad-CAM

We also implemented Grad-CAM to get a better idea of why the model makes a particular prediction.

It creates a heatmap showing which areas of the image influenced the prediction most. We use PyTorch hooks to collect information from the last convolutional layer and its gradients. These are then used to create a heatmap that is displayed over the original photo.

Ideally, the heatmap should highlight the food itself rather than irrelevant areas such as the plate or table. This helps us understand what the model is focusing on.

## Unit Tests

We wrote **22 unit tests using pytest**. There are 15 test functions, with two of them using multiple inputs: five image formats or color modes and four types of invalid file content. This gives us 22 test cases in total.

The tests cover several important areas:

- **Predictions:** Check that the Top-3 results are sorted correctly and that probabilities add up to approximately 1.
- **Result information:** Make sure nutrition details and prediction time are included.
- **Image support:** Test PNG, JPEG, and WEBP images, including RGB, RGBA, grayscale, and palette modes.
- **Input types:** Check that file paths, file objects, PIL images, and NumPy arrays are supported.
- **Consistency:** Make sure the same image produces the same result when predicted repeatedly.
- **Top-K handling:** Check what happens when `top_k` is larger than the number of available classes.
- **Invalid uploads:** Test empty or invalid bytes, truncated JPEGs, missing files, directories, images that are too small, and unsupported input types.
- **Error handling:** Make sure `predict_safe()` returns errors instead of crashing the application.
- **Model loading:** Check that a missing model file produces a helpful error.
- **Nutrition database:** Verify that all seven classes have corresponding nutrition information.
- **Grad-CAM:** Check that the generated heatmap has the expected dimensions and values.

The tests use a small randomly initialized model saved in a temporary folder. This allows them to run in a few seconds without downloading the actual trained model or dataset.

**All 22 test cases pass.**
