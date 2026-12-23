# Final multi-fold / multi-seed results, held-out CRC-VAL-HE-7K accuracy (%)

Source: `external_7k.accuracy` of each run's metrics.json (records under `run_records/`, see `run_records/README.md`); written by `scripts/build_interim_table.py`.
Packed trainer (train_pack.py), FP32. Three folds x three seeds for pack A; fold 0 x three seeds for every variant.

## Three folds x three seeds

| Model | f0_s1 | f0_s2 | f0_s3 | f1_s1 | f1_s2 | f1_s3 | f2_s1 | f2_s2 | f2_s3 |
|---|---|---|---|---|---|---|---|---|---|
| MicroPathMamba (student) | 95.097 | 95.683 | 95.766 | 94.039 | 94.345 | 95.599 | 94.694 | 95.696 | 94.805 |
| MicroPathMamba-CNN | 95.376 | 94.694 | 95.752 | 94.485 | 94.735 | 95.515 | 94.429 | 94.666 | 94.972 |
| EfficientNet-Lite0 | 96.045 | 95.822 | 95.961 | 95.028 | 96.086 | 96.741 | 95.668 | 95.543 | 94.011 |
| MobileNetV4-Conv-S | 95.599 | 96.017 | 95.097 | 95.418 | 94.429 | 95.265 | 95.543 | 95.279 | 95.864 |
| RepViT-M0.9 | 95.070 | 95.515 | 94.861 | 94.861 | 94.944 | 94.610 | 96.254 | 95.641 | 95.084 |

## Fold 0, seeds 1-3

| Model / variant | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Student | 95.097 | 95.683 | 95.766 |
| No SSM blocks | 95.376 | 94.694 | 95.752 |
| One SSM block | 95.641 | 96.351 | 94.136 |
| N=4 | 95.097 | 95.446 | 95.181 |
| N=8 | 95.390 | 96.769 | 95.613 |
| N=32 | 95.139 | 96.170 | 96.337 |
| 2 heads | 95.599 | 96.755 | 94.582 |
| 8 heads | 94.666 | 95.668 | 95.822 |
| Causal scan | 96.045 | 94.889 | 95.265 |
| No decay mask | 95.543 | 95.808 | 95.822 |
| Softmax attention | 95.279 | 95.613 | 95.111 |

Values are external_7k.accuracy x 100 rounded to 3 decimals; the paper's means, sample SDs and paired differences are computed from these values.

## INT8, fold 0 seed 3

| Variant | Decay in float | All INT8 (NPU decay) |
|---|---|---|
| Student | 95.515 | 95.515 |
| No SSM blocks | 96.490 | -- |
| One SSM block | 94.721 | 94.694 |
| N=4 | 94.875 | 94.875 |
| N=8 | 96.434 | 96.449 |
| N=32 | 96.351 | 96.351 |
| 2 heads | 94.554 | 94.513 |
| 8 heads | 96.240 | 96.198 |
| Causal scan | 95.738 | 95.724 |
| No decay mask | 96.198 | -- |
| Softmax attention | 95.097 | -- |

