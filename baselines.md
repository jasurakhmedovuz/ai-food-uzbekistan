# Baselines (Member 3)

**Code:** `src/baseline.py`

## Why baselines?
A CNN is expensive to train. Baselines tell us whether it is actually worth it. They answer the
question: *is the CNN learning more than just colour and simple shapes?* Every model is
evaluated on the **same frozen test set** of 524 images.

## The four baselines
| ID | Method | What it tests |
|---|---|---|
| E0a | **Majority class:** always predict the most common training class | The lowest possible "model" |
| E0b | **Random guess**, using the training class frequencies | Chance level |
| E1a | **HSV colour histogram + HOG → Logistic Regression** | Hand-crafted features, linear model |
| E1b | **Same features → Random Forest** (300 trees, balanced class weights) | Hand-crafted features, non-linear model |

## The hand-crafted features
Each image is resized to 128×128 and turned into a vector of **1,860 numbers**:
- **HSV colour histograms** (3 channels × 32 bins): *which colours* appear in the photo.
  Plov is yellow-orange, shashlik is brown, shurpa has a lot of broth.
- **HOG** (Histogram of Oriented Gradients; 9 directions, 16×16-pixel cells): *which edge
  directions* appear in each part of the image, a rough description of shapes and texture.

## Accuracy vs. macro-F1
- **Accuracy** = the share of all test images predicted correctly.
- **Macro-F1** = the F1 score (balance of precision and recall) computed **for each class
  separately and then averaged**. Every class counts equally, including small ones like achichuk.

The majority baseline shows why this matters: it gets **17.2% accuracy**, but only **4.2% macro-F1**,
because it never predicts six of the seven classes. Macro-F1 exposes that.

## Results (test set, 524 images)
| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| E0a Majority | 17.2% | 4.2% |
| E0b Random | 14.7% | 14.5% |
| E1a HOG + Logistic Regression | 67.2% | 66.8% |
| E1b HOG + Random Forest | **74.4%** | **74.9%** |

Chance level for 7 classes is about 14%. Hand-crafted features already reach 74.4%, so this is
the number our CNNs must beat. (They do: the selected CNN, E3, reaches 84.0%.)
