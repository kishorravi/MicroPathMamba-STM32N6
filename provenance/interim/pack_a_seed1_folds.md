# Pack A, seed 1: external CRC-VAL-HE-7K accuracy (%) per fold

Trainer: train_pack.py (all five models see the same batches), 30 epochs, early stopping patience 8, best epoch by validation loss, label smoothing 0.1, AdamW 3e-4, wd 0.05, one-cycle, AMP, batch 64, 224 px. Colab L4. Folds from make_folds.py --seed 123.
SD is the sample SD (n-1, statistics.stdev) over the three folds.

| Model | Fold 0 | Fold 1 | Fold 2 | Mean ± SD |
|---|---|---|---|---|
| MicroPathMamba (student) | 95.10 | 94.04 | 94.69 | 94.61 ± 0.53 |
| MicroPathMamba-CNN | 95.38 | 94.48 | 94.43 | 94.76 ± 0.53 |
| EfficientNet-Lite0 | 96.04 | 95.03 | 95.67 | 95.58 ± 0.51 |
| MobileNetV4-S | 95.60 | 95.42 | 95.54 | 95.52 ± 0.09 |
| RepViT-M0.9 | 95.07 | 94.86 | 96.25 | 95.39 ± 0.75 |

Source: runs_v2/<model>/f{0,1,2}_s1/metrics.json, key external_7k.accuracy.
