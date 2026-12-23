# Calibration selection for the best-practical INT8 table (Table `tab:fairq`)

These are the scripts exactly as they ran on 2026-12-19, 17:02 to 17:38 UTC, with their logs. Nothing was edited afterwards.

| File | What it does |
|---|---|
| `prepval.py` | Draws the selection set: 120 patches per class from fold 0 of `folds.csv` (`random_state=1`), 1,080 in total |
| `prep.py` | Draws 512 calibration patches from folds 1 and 2 (`random_state=0`) and a 1,080-patch test subset (see below) |
| `qexp.py` | `q()`: ONNX Runtime static quantization, QDQ, INT8 per-channel weights, INT8 activations |
| `select.py <model>` | Quantizes with MinMax (512 patches), percentile 99.9, percentile 99.99 and entropy (128 patches each) and writes `sel_<model>.json` as `{method: [validation accuracy, test-subset accuracy]}` |
| `tiebreak.py` | Makes the choice and writes `picks.json` |
| `final.sh`, `final.log` | Copies the chosen graphs to `*_int8_best.onnx` and evaluates them on all 7,180 test patches |
| `select.log` | Output of `select.py` |
| `grid.py`, `grid2.py`, `dbg.py`, `grid.log` | Earlier exploration, not used for the choice |
| `quantize_onnx.py` | The version of `scripts/quantize_onnx.py` that made the uniform MinMax graphs (equal to commit 5f66cbe) |

**Rule** (`tiebreak.py`): highest accuracy on the 1,080 validation patches; ties go to the higher top-1 agreement with the FP32
graph on the same patches, then to the order MinMax, percentile 99.99, percentile 99.9, entropy.

**Disclosure.** `select.py` and the exploratory scripts also printed accuracy on 1,080 patches of CRC-VAL-HE-7K. `tiebreak.py`
reads only the validation accuracy (element 0 of each pair) and the agreement on validation patches, so these numbers do not
enter the choice, but they were visible while the scripts were run. For FastViT-T8 the rule picked percentile 99.99 although
percentile 99.9 scored higher on the test subset (94.72 against 89.07); the paper keeps the rule's pick.

**Code state.** The scripts ran from a scratch folder on a working tree between commits 843c45e and a447a79.

## Run it again

    bash provenance/calibration_selection/run_selection.sh <NCT-CRC-HE-100K> <CRC-VAL-HE-7K> <deploy dir> <work dir> [model ...]

`run_selection.sh` was added on 2026-12-23. It copies the scripts to the work folder and replaces only their hard-coded paths.
`<deploy dir>` holds the FP32 graphs from the release asset `fp32_onnx.zip`. Use a CPU with VNNI: without it the ONNX Runtime
integer kernels saturate and the accuracies are wrong.

**Re-run on 2026-12-23.** All five released `models/onnx/*_int8_best.onnx` graphs were regenerated with these scripts and have the
same SHA-256 as the released files. The accuracy pairs of MobileNetV3-Small, MobileNetV4-Conv-S and MobileOne-S0 are identical to
`sel_<model>.json` for every method. The scoring was not repeated for all methods on the other six models: the entropy and
percentile calibration of FastViT-T8, EfficientNet-Lite0 and RepViT-M0.9 can need more than 8 GB, so run one model at a time.
