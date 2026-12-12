# Selected model: E3_cnn4_aug_sched

## Per-class report (test set)

```
              precision    recall  f1-score   support

    achichuk      0.974     0.864     0.916        44
      lagman      0.765     0.833     0.798        90
       manti      0.927     0.823     0.872        62
        plov      0.778     0.933     0.848        90
       samsa      0.860     0.822     0.841        90
    shashlik      0.866     0.789     0.826        90
      shurpa      0.839     0.810     0.825        58

    accuracy                          0.840       524
   macro avg      0.859     0.839     0.846       524
weighted avg      0.846     0.840     0.840       524

```

## Most confused pairs (true → predicted)

- shashlik → lagman: 10 images
- lagman → plov: 10 images
- shashlik → plov: 8 images
- shurpa → samsa: 6 images
- samsa → shashlik: 6 images
- shurpa → lagman: 4 images
