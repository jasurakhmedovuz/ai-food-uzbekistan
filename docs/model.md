# Model and training (M4)

## UzbekFoodNet layers
UzbekFoodNet is our own CNN. We train it from random weights, without any pretrained model.
- **Input:** a 3×224×224 colour photo.
- **Stem:** Conv 3×3 with stride 2 → BatchNorm → ReLU. Stride 2 halves the image size (112×112), so training is about 4× cheaper.
- **4 conv blocks** with 32, 64, 128 and 256 channels. Each block is [Conv 3×3 → BatchNorm → ReLU] twice, then MaxPool (halves the size) and Dropout2d. After the 4 blocks we have 256×7×7.
- **Head:** Global Average Pooling (one number per channel) → Dropout → Linear 256→128 → ReLU → Dropout → Linear 128→7 (one score per dish).

We use Global Average Pooling instead of Flatten because it needs far fewer parameters, so the model overfits less on our small dataset.

## BatchNorm, OneCycle LR, early stopping
- **BatchNorm** normalises the outputs of each layer inside a batch. This keeps training stable when starting from scratch and allows a higher learning rate.
- **OneCycle LR** changes the learning rate during training. In the first 25% of steps it rises to the maximum (3e-3), then it slowly drops to almost zero. The high phase helps the model learn fast, and the low phase helps it settle in a good solution.
- **Early stopping:** after every epoch we measure macro-F1 on the validation set and keep the best weights. If it does not improve for several epochs in a row (the "patience"), training stops. The final model is the best epoch, not the last one.

## Experiments E2, E3, E4
| | E2 | E3 | E4 |
|---|---|---|---|
| Network | 2 blocks (32, 64) | 4 blocks | 4 blocks, 1.5× wider (48–384) |
| Augmentation | none | standard | strong |
| Optimizer | Adam, lr 1e-3 | AdamW, lr 3e-3 | AdamW, lr 3e-3 |
| LR schedule | constant | OneCycle | OneCycle |
| Max epochs / patience | 20 / 6 | 35 / 10 | 50 / 14 |
| Regularisation | light dropout | dropout + label smoothing | more dropout and weight decay |

E2 is a simple starting point, E3 adds depth and training tricks, and E4 tests whether a bigger model with stronger regularisation separates similar dishes better (for example manti and samsa). We pick the winner by **validation macro-F1**. The test set is used only once, to report the final result.
Code: src/model.py, src/train.py
