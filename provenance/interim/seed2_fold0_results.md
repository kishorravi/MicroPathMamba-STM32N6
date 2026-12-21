# Fold 0 external 7K accuracy (%), seeds 1 and 2 (read 21 Dec 2026, 14:55 UTC)

Source: runs_v2/<model>/f0_s{1,2}/metrics.json (external_7k.accuracy).

| Model / variant | Seed 1 | Seed 2 | Mean |
|---|---|---|---|
| MicroPathMamba (2 blocks, N=16, 4 heads, bidir, INT8 decay, SSD) | 95.10 | 95.68 | 95.39 |
| MicroPathMamba-CNN | 95.38 | 94.69 | 95.04 |
| EfficientNet-Lite0 | 96.04 | 95.82 | 95.93 |
| MobileNetV4-S | 95.60 | 96.02 | 95.81 |
| RepViT-M0.9 | 95.07 | 95.52 | 95.30 |
| 1 block (b1) | 95.64 | 96.35 | 96.00 |
| N=4 | 95.10 | 95.45 | 95.28 |
| N=8 | 95.39 | 96.77 | 96.08 |
| N=32 | 95.14 | 96.17 | 95.66 |
| 2 heads | 95.60 | 96.75 | 96.18 |
| 8 heads | 94.67 | 95.67 | 95.17 |
| Causal scan | 96.04 | 94.89 | 95.47 |
| No decay mask (nodecay: decay = 1) | 95.54 | 95.81 | 95.68 |
| Attention mixer | 95.28 | 95.61 | 95.45 |

Seed-to-seed swings reach 1.4 points, so with two seeds no ablation is clearly separated from the default. Seed 3 (Kaggle) is running.

## Pack A, seed 2, fold 1 (read 21 Dec 2026, 22:15 UTC)

| Model | External 7K | Internal CV |
|---|---|---|
| MicroPathMamba | 94.35 | 99.82 |
| MicroPathMamba-CNN | 94.74 | 99.79 |
| EfficientNet-Lite0 | 96.09 | 99.85 |
| MobileNetV4-S | 94.43 | 98.88 |
| RepViT-M0.9 | 94.94 | 99.83 |
