# Cleaning and preprocessing (Member 2)

**Code:** `src/preprocessing.py`

## What `clean` does, in order
1. **Decode every image fully.** Broken, truncated or fake image files are removed.
2. **Remove images that are too small** (short side under 80 px) and almost blank images
   (pixel standard deviation under 3). They carry no useful information.
3. **Convert everything to RGB**, handling PNG transparency, grayscale, CMYK and EXIF rotation,
   so every image has the same 3 colour channels.
4. **Remove exact duplicates** (MD5 hash of a small 64×64 copy) and **near-duplicates** (dHash, see below).
5. **Resize** so the short side is 256 px. Training later crops this to 224×224.

**Result:** 4,963 images → **4,878 kept**. Removed: **49 near-duplicates** and **36 too-small images**.

## How dHash finds near-duplicates
dHash ("difference hash") is a perceptual hash that we implemented ourselves with NumPy:
1. Convert the image to grayscale and shrink it to 9×8 pixels.
2. In each row, compare every pixel with its right neighbour: brighter → 1, otherwise → 0.
3. That gives 8 × 8 = **64 bits**, a fingerprint of the image's rough structure.

The same photo saved at a different size, compressed differently or slightly edited gets almost
the same fingerprint, while a different photo gets a very different one.

## Hamming distance
To compare two fingerprints we count how many of the 64 bits differ. This is the **Hamming
distance**. If it is **4 or less**, we treat the two images as near-duplicates and keep only
the first one. If the two copies have different class labels, the cleaning report marks it as
`DIFFERENT CLASS — check labels!`.

## Augmentation (training set only)
During training each image is randomly changed every epoch, so the model sees more variety:
random crop (`RandomResizedCrop`), horizontal flip, rotation up to 15°, and colour jitter
(brightness and contrast ±25%), which imitates different lighting at home, in a restaurant or
on a phone camera. The "strong" version used in E4 adds tighter crops, vertical flips,
rotation up to 20° and `RandomErasing`.

**Why only on train?** Validation and test must measure performance on real, unchanged photos.
If we augmented them, the scores would change from run to run and would not reflect real use.

## Normalisation
All images are normalised with the ImageNet mean and standard deviation. The same function is
used for training and for the app (`get_eval_transform`), so preprocessing cannot differ
between training and the demo.

**Figure:** `docs/figures/before_vs_after.png` shows examples before and after cleaning and augmentation.


## Cleaning results

Numbers from `data/processed/cleaning_report.json` (settings: dHash threshold 4, minimum short side 80 px).

| Dish | Before cleaning | After cleaning | Removed |
|---|---:|---:|---:|
| achichuk | 295 | 294 | 1 |
| lagman | 902 | 892 | 10 |
| manti | 421 | 411 | 10 |
| plov | 665 | 660 | 5 |
| samsa | 764 | 743 | 21 |
| shashlik | 1,520 | 1,491 | 29 |
| shurpa | 396 | 387 | 9 |
| **Total** | **4,963** | **4,878** | **85** |

- **49** near-duplicates (dHash, Hamming distance ≤ 4)
- **36** images that were too small (short side under 80 px)

Most removals were in shashlik and samsa, the two largest classes, where the same photo was often
saved more than once. Without this step, copies of one photo could end up in both train and test.

![Before and after cleaning and augmentation](figures/before_vs_after.png)
