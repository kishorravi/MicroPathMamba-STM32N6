# Trained models (ONNX)

Fold 0, seed 1 models behind the main tables of the paper. Input `1x3x224x224`, ImageNet mean/std
normalisation. Class order: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM. Check files with
`cd onnx && sha256sum -c ../SHA256SUMS`.

Accuracy is on CRC-VAL-HE-7K (host ONNX Runtime), as reported in the paper.

| File in `onnx/` | Model | Precision / calibration | Acc (%) |
|---|---|---|---|
| micropathmamba_fp32.onnx | MicroPathMamba, no distillation | FP32 | 95.77 |
| micropathmamba_kd-mambavision_t_fp32.onnx | MicroPathMamba, distilled | FP32 | 94.90 |
| student_nokd_int8.onnx | MicroPathMamba, no distillation | INT8, MinMax, FP32 decay | 96.07 |
| student_int8.onnx | MicroPathMamba, distilled | INT8, MinMax, FP32 decay | 95.63 |
| student_nokd_int8_npudecay.onnx | MicroPathMamba, no distillation | all-INT8 decay | 96.10 |
| student_int8_npudecay.onnx | MicroPathMamba, distilled | all-INT8 decay | 95.63 |
| micropathmamba_cnn_int8.onnx | CNN ablation (no SSM) | INT8, MinMax | 94.44 |
| efficientnet_lite0_int8.onnx | EfficientNet-Lite0 | INT8, MinMax (also best-practical) | 96.02 |
| mobilenetv3_s_int8.onnx / _int8_best.onnx | MobileNetV3-Small | MinMax / percentile 99.9 | 41.23 / 91.14 |
| mobilenetv4_s_int8.onnx / _int8_best.onnx | MobileNetV4-Conv-S | MinMax / percentile 99.9 | 78.96 / 95.49 |
| mobileone_s0_int8.onnx / _int8_best.onnx | MobileOne-S0 | MinMax / percentile 99.99 | 91.53 / 94.15 |
| repvit_m0_9_int8.onnx / _int8_best.onnx | RepViT-M0.9 | MinMax / percentile 99.9 | 4.96 / 96.04 |
| fastvit_t8_int8.onnx / _int8_best.onnx | FastViT-T8 | MinMax / percentile 99.99 | 93.36 / 91.46 |

Not included: PyTorch checkpoints (`best.pt`), the Mamba teachers and the large baselines.

The baselines are fine-tuned from ImageNet weights distributed with `timm`. The licence of each
upstream model (for example Apple's for MobileOne and FastViT) continues to apply to these files.
Training data: NCT-CRC-HE-100K (Kather et al., CC BY 4.0). Research use only; not a medical device.
