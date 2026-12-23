# Per-run records of the multi-fold, multi-seed runs (Table tab:interim)

All runs use `train_pack.py` (fold split of `make_folds.py`, seed 123; held-out test set: all 7,180 CRC-VAL-HE-7K patches).
`../final_grid_results.md` lists every per-run accuracy used in the table; `scripts/check_numbers.py` recomputes the table from it.

| Source | Runs | Records here |
|---|---|---|
| Colab, NVIDIA L4 | seeds 1 and 2, all folds and packs run there | `colab_metrics_compact.json`: per run, internal-CV and held-out [accuracy, balanced accuracy, macro F1, MCC, kappa, AUC, ECE], epochs, loader workers, channels_last flag, whether an env.json was written. `env_colab_l4.json`: the environment (Python 3.13, PyTorch 2.14.1+cu130, CUDA 13.0, timm 1.0.32, numpy 2.4.6, ONNX 1.24.0, ONNX Runtime 1.32.0; full pip freeze summarised by its sha256). |
| Kaggle, Tesla T4 x2 | seed 3 | `kaggle/<model>_f<fold>_s3/metrics.json` (full metrics.json written by train_pack.py) and `env.json` where it was written (Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, timm 1.0.30, numpy 2.1.3, ONNX 1.23.2, ONNX Runtime 1.32.0). `kaggle_run_lines.jsonl`: the metrics and environment printed by `kaggle/int8_kaggle.ipynb` for every seed-3 run, at full precision. |

## Runs without env.json

`train_pack.py` writes env.json only from commit ee5d7e4 on. The 34 Colab runs started before that commit (all seed-1 runs, and the fold-0 seed-2 runs of the student, the CNN ablation, the three baselines and packs B) have none; `has_env` in `colab_metrics_compact.json` marks them. Their library versions were not logged. `env_colab_l4.json` comes from a later session of the same Colab L4 runtime type and is the closest record, but the versions of the earlier sessions may differ.

## INT8 of the ablations

`kaggle/int8_kaggle.ipynb` runs `scripts/ablation_int8.sh` on the fold-0 seed-3 checkpoints (Kaggle CPU): QDQ, per-channel weights, MinMax calibration on 512 training patches, with the decay sub-graph kept in floating point (`decayfp`) or fully INT8 (`npudecay`). Results: `int8_f0_s3.json` (held-out accuracy as printed in the notebook log, 4 decimals). The same run evaluated the FP32 ONNX exports of the student (0.9577), CNN ablation (0.9577), N=32 (0.9639) and causal-scan (0.9525) variants, which match their PyTorch accuracies, so the INT8 loss of these checkpoints comes from quantization, not export.
