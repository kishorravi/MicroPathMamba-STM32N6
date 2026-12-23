# Provenance of the numbers in the manuscript

Written by `scripts/make_provenance.py`. Keys are the LaTeX labels in `paper/manuscript.tex`. Scripts are in `scripts/` or `provenance/`; source files are in `provenance/` unless a path starts with `stm32/` or `predictions/`.

## Data splits

- **D1**: Fold 0 of make_folds.py (stratified 3-fold, seed 123, patch level) on NCT-CRC-HE-100K for training and validation; all 7,180 CRC-VAL-HE-7K patches for testing.
- **D2**: As D1, but folds 0 to 2 of the same split are used as listed in interim/final_grid_results.md.
- **D3**: No image data: the compiled graph only.

## Environments

- **E1**: Training: Kaggle T4 (Swin-T and ResNet-50: Colab A100), Python 3.13 image (digest sha256:fc720c15545e of kaggle-private-byod/python). The PyTorch and timm versions inside it were NOT LOGGED.
- **E2**: Host evaluation and quantization: PyTorch 2.16.0, timm 1.0.32, ONNX 1.24.0, ONNX Runtime 1.29.0.
- **E3**: ST Edge AI Core 4.0.1, stedgeai analyze.
- **E4**: ST Edge AI Core 4.1.0, Model Bench, STM32N6570-DK.
- **E5**: Multi-seed training with train_pack.py: Colab L4 and A100 (L4 environment: PyTorch 2.14.1+cu130, timm 1.0.32; env.json in interim/run_records/env_colab_l4.json; runs before commit ee5d7e4 wrote no env.json, see interim/run_records/README.md) and Kaggle T4 x2 (PyTorch 2.11.0+cu130, timm 1.0.30; interim/run_records/kaggle/*/env.json). INT8 of the ablations: Kaggle CPU, quantized with ablation_int8.sh, evaluated as in E7.
- **E6**: Environment NOT RECORDED.
- **E7**: INT8 cross-check: Kaggle CPU without VNNI, graph optimisations disabled; ONNX Runtime 1.29.0, ONNX 1.24.0, PyTorch 2.11.0+cpu, timm 1.0.32.

## Model files

- **C**: PyTorch checkpoint, in release v36-artifacts (hashes and licences in checkpoints.csv). Swin-T, ResNet-50 and 62 of the 72 packed runs are not released.
- **O**: ONNX files in models/ (hashes in models/SHA256SUMS).
- **N**: No model file needed.

## Status

- **Recomputed**: `scripts/check_numbers.py` or `scripts/check_prose.py` reproduces the checked values (see `check_report.md` and `prose_report.md`).
- **Source file**: the source is identified but the values are not recomputed.
- **Gap**: something needed to trace or reproduce a value is missing.

| Item | Content | Split | Seed | Env. | Model | Script | Source | Status | Note |
|---|---|---|---|---|---|---|---|---|---|
| tab:repro | Reproducibility settings | D1 | 1, 2 | E1, E2 | N | train.py, make_folds.py | -- | Source file | Settings, not results |
| tab:tierA | Tier A accuracy | D1 | 1 | E1 | C | train.py; check_numbers.py | predictions/fold0_seed1/ | Recomputed | Parameters and GMACs checked against complexity/. MambaVision: values of its authors |
| tab:perclass | Per-class F1 | D1 | 1 | E1 | C | train.py; check_numbers.py | predictions/fold0_seed1/ | Recomputed | -- |
| tab:calib | Temperature scaling | D1 | 1 | E1 | C | check_numbers.py | predictions/fold0_seed1/ | Recomputed | T is fitted on fold-0 validation |
| tab:tierB | STM32N6 compile analysis | D3 | -- | E3 | N | export_onnx.py, import_tierb.py | stm32/tierB_analyze/*.csv | Recomputed | Architecture-only weights; VMamba-T and MambaVision-T failures were entered by hand |
| tab:tierC | INT8 accuracy and footprint | D1 | 1 | E2, E3, E7 | O | quantize_onnx.py, evaluate.py, check_numbers.py | predictions/onnx/, stm32/tierC_int8_host_2026-12-19.json, int8/float_qdq_check_2026-12-23.json | Recomputed | INT8 values confirmed in E7 within 0.2 points |
| tab:fairq | Best-practical INT8 | D1 | 1 | E2, E7 | O | calibration_selection/select.py, calibration_selection/tiebreak.py, check_numbers.py | predictions/onnx/, calibration_selection/, int8/calibration_picks.json | Recomputed | Original selection scripts and logs released. They also printed accuracy on a test subset, which the rule does not use (calibration_selection/README.md) |
| tab:tierB_board | Student on the board | D3 | 1 | E4 | O | stm32/board_repeated/pool_sessions.py | stm32/board_repeated/*.json | Source file | -- |
| tab:board | On-board latency and memory | D3 | 1 | E4 | O | stm32/board_repeated/ | board/baselines_trained_pooled_2026-12-20.csv | Recomputed | Latency, flash, RAM and arch-only latency checked against the session files |
| tab:stain | Stain-variation check | D1 | 1 | E6 | C | stain_robustness.py, check_numbers.py | stain/*.csv | Recomputed | Per-image predictions in release v36-artifacts. Library versions not recorded |
| tab:extperclass | Sensitivity and specificity per class | D1 | 1 | E1 | C | stain_tables.py; check_numbers.py | predictions/fold0_seed1/ | Recomputed | -- |
| tab:interim | Multi-fold and multi-seed runs, mixer ablations | D2 | 1, 2, 3 | E5 | C | train_pack.py; ablation_int8.sh; build_interim_table.py | interim/final_grid_results.md; interim/run_records/ | Recomputed | Recomputed by check_numbers.py from the per-run accuracies in final_grid_results.md, which interim/run_records/ ties to the run metrics. train_pack.py and ablation_int8.sh are in PR 13 of the code repository. Latency column: board sessions (E4) |
| tab:selective | Selective prediction | D1 | 1 | E1 | C | check_numbers.py | predictions/fold0_seed1/ | Recomputed | -- |
| supp. tables | Full metrics, calibration, paired tests, student per class | D1 | 1 | E1 | C | make_figures.py; check_numbers.py | predictions/fold0_seed1/ | Recomputed | Bootstrap intervals are not recomputed |
| supp. INT8 | INT8 agreement table | D1 | 1 | E2 | O | make_figures.py; check_numbers.py | predictions/onnx/ | Recomputed | FastViT-T8 predictions made again from the released model (predictions/README.md) |
| supp. complexity | Parameters, GMACs, ONNX nodes | D3 | -- | E2 | N | model_figures.py; check_numbers.py | complexity/ | Recomputed | Regenerated 2026-12-23 with identical counts |
| Data figures | Figures drawn from predictions and histories | D1 | 1 | E1 | C | make_figures.py | predictions/fold0_seed1/, complexity/ | Source file | The merged board JSON used as input was not kept |
| Model figures | Architecture, equivalence, operator figures | D3 | -- | E6 | N | arch_diagram.py, model_figures.py | -- | Source file | Labels of the parameters-vs-GMACs plot were redrawn with a temporary script |
| Screenshots | Model Bench and Colab screenshots | D3 | -- | E4 | N | manual captures | -- | Source file | -- |
| Numbers in prose | Abstract, highlights, conclusion, text | D1, D2 | 1 to 3 | E1, E2, E4, E5 | C | check_prose.py | prose_report.md | Recomputed | Every number in the abstract, highlights and conclusion; result values in Results and Discussion. Numbers without a source, such as settings and literature values, are listed in the report |

## Remaining gaps

- The commit of the packed runs of tab:interim was not recorded; for 10 of the 72 runs it is inferred from the start time. The commit of Swin-T and ResNet-50 is also inferred, and the state of their working tree is unknown.
- The checkpoints of Swin-T, ResNet-50 and 62 packed runs, and the test predictions of those 62 runs, are not released. Their per-run metrics are in interim/run_records/.
- The exact PyTorch and timm versions of the fold-0, seed-1 training runs were not logged.

## Closed since V35

- The fold file is released (folds/folds.csv.gz); all six Kaggle training sessions used this file, byte for byte.
- run_commits.csv gives the commit and working-tree status of every run. 16 of the 18 main runs are verified against their saved clones, all with a clean working tree. train.py and evaluate.py now record both in env.json.
- Release v36-artifacts holds 26 PyTorch checkpoints, the FP32 ONNX graphs and the predictions on perturbed images.
- Validation and test predictions with labels are in predictions/.
