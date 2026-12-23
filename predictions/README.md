# Predictions and labels

Softmax outputs of the models in the paper with the true labels, so every accuracy, F1, MCC, AUC, calibration and paired test
can be recomputed without a GPU:

    python scripts/check_numbers.py     # tables
    python scripts/check_prose.py       # abstract, highlights, text and conclusion

| Path | Content |
|---|---|
| `fold0_seed1/<model>/f0_s1/ext_preds.npz` | CRC-VAL-HE-7K, 7,180 patches, 18 models (PyTorch FP32) |
| `fold0_seed1/<model>/f0_s1/val_preds.npz` | Fold-0 validation patches of NCT-CRC-HE-100K, 33,334 patches |
| `fold0_seed1/<model>/f0_s1/{metrics.json,history.csv}` | Metrics, arguments and per-epoch log written by `train.py` |
| `onnx/<name>/preds.npz` | CRC-VAL-HE-7K outputs of the exported FP32 and INT8 ONNX graphs, written by `evaluate.py` |
| `multi_seed/<model>/<run>/` | CRC-VAL-HE-7K outputs, metrics and logs of 10 of the 72 packed runs of Table `tab:interim` |
| `crc_val_he_7k_index.csv` | File name and label of each row of the CRC-VAL-HE-7K arrays |

Each `.npz` holds `probs` (float32, one row per patch) and `labels`. Classes 0 to 8: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR,
TUM. Rows of `val_preds.npz` follow the fold-0 rows of `provenance/folds/folds.csv.gz`. The row order was checked against the
dataset: the labels match row by row, and the released checkpoints and ONNX graphs give the same outputs when run again.

The outputs for the perturbed images of the stain table are in the release asset `stain_predictions_all.zip`.

## FastViT-T8

Until V35 the FastViT-T8 ONNX predictions (93.13% FP32, 89.30% INT8) did not match the released model. They came from an export
made at 12:16 UTC on 2026-12-19 from an unfinished checkpoint: the Kaggle session had stopped at its time limit after epoch 20
of 30. The next session resumed the run and finished it, and the released files were exported from the final checkpoint, but
the old predictions were not replaced. `onnx/fastvit_t8_{fp32,int8,int8_best}` were made again on 2026-12-23 from the final
checkpoint's graphs: 94.96% FP32 (the same class as the PyTorch model on all 7,180 patches), 93.36% INT8 with MinMax and
91.46% with percentile 99.99, the values in the paper. No accuracy in the paper used the old files.

## Not available

- Test predictions of the other 62 packed runs. They are kept on the authors' Google Drive; their
  per-run metrics are in `provenance/interim/run_records/`.
