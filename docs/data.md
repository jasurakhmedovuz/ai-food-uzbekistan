# Data collection and split (M1)

**Code:** `src/data_collection.py`

## What is CAFD?
The Central Asian Food Dataset (CAFD) is a public dataset from ISSAI, Nazarbayev University
(Hugging Face: `issai/Central_Asian_Food_Dataset`, licence CC BY-NC 4.0, academic use only).
It has 16,402 images in 42 food classes.

## Which classes did we merge?
We keep only 7 Uzbek dishes and merge CAFD's sub-types into them:
- achichuk = achichuk
- lagman = lagman-fried, lagman-w-soup, lagman-wo-soup
- manti = manty
- plov = plov
- samsa = samsa
- shashlik = shashlyk-chicken, shashlyk-chicken-v, shashlyk-kuskovoi, shashlyk-kuskovoi-v, shashlyk-minced-meat
- shurpa = shorpa

This gives 4,963 images. The other 29 classes are ignored.

## Why do we split after removing duplicates?
We ignore CAFD's own split. We merge all images, remove duplicates first, and only then make
our own train/val/test split. If we split first, two copies of the same photo could end up in
train and in test. The model would be tested on a photo it has already seen, and the test
score would be too high. The split code also stops with a `LEAKAGE` error if the same image
(same MD5 hash or file) appears in two splits.

## Why cap each class at 600?
After cleaning, shashlik had 1,491 images but achichuk only 294. With all images kept, the
model could get a good score just by predicting shashlik often. So we cap every class at
min(3 x smallest class, 600) = 600. This keeps 3,492 of the 4,878 clean images. The rest of
the imbalance is handled in training with a class-weighted loss.

## Final split
Stratified, seeded (SEED = 42) 70/15/15 split: 2,444 train, 524 val, 524 test images.
The test split is frozen (`data/splits/test.csv`), and all experiments use the same 524 images.
