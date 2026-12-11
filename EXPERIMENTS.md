# Experiment guide: from zero to a results-filled manuscript

## Quick path (what we actually run)

The Mac and Kaggle split the work:

| Where | What | How |
|---|---|---|
| **Kaggle** (free T4 GPU) | All training, including the MambaVision teacher | Upload `kaggle/micropathmamba_kaggle.ipynb` to Kaggle, set GPU T4 x2 and Internet on, then Save & Run All. Download `kaggle_results.zip` when it finishes. |
| **Mac** | Checks, ONNX/INT8, accuracy of the INT8 model, manuscript tables, STM32 | Unzip the Kaggle results into this folder, then run `caffeinate -i bash scripts/mac_run.sh`. |
| **STM32N6570-DK** | Latency, energy and memory on the board | Follow `stm32/README.md`, then fill in `results/stm32_measurements.json`. |

The phase sections below describe the full plan in detail.

Every result lands in `runs/` or `results/`. After **each** phase, run:

```bash
python scripts/stats.py --runs runs --ref micropathmamba_kd-mambavision_t   # once the student exists
python scripts/fill_manuscript.py                                            # tables + abstract numbers
```

Then recompile `paper/manuscript.tex` on Overleaf. Anything not measured yet stays a red **XX**, so the paper is always honest about what is done.

Times are rough estimates for one RTX 4090 with data on an SSD.

**Which machine runs what**

| Machine | Device | Runs |
|---|---|---|
| Linux PC or cloud with an NVIDIA GPU (Kaggle/Colab are fine) | CUDA | everything, and the **only** option for MambaVision and VMamba, which need `mamba-ssm` CUDA kernels |
| Apple Silicon Mac | MPS, chosen automatically | the student, its no-SSM ablation and the timm baselines (MobileNet, ConvNeXt, Swin, EfficientViT, ResNet) |

On a Mac:

- Install with `pip install torch torchvision timm scikit-learn scipy pandas matplotlib pillow onnx onnxruntime`. Skip `mamba-ssm`, `causal-conv1d` and `mambavision`.
- Use `--workers 4`.
- A MacBook Air has no fan and slows down under long load, so plan on overnight runs for the student.

---

## Phase 0: setup and smoke test (≈ 1 hour)

```bash
conda create -n mambapath python=3.10 -y && conda activate mambapath
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python tests/test_ssd_equivalence.py            # must print PASS
python -m models.micropathmamba                 # must print params: 2.35 M | output: (2, 9)
python scripts/make_folds.py --data /data/NCT-CRC-HE-100K --out folds.csv --seed 123

# 2-3 minutes each, on a tiny subset; outputs go to runs_smoke/ and never reach the paper
for M in micropathmamba mobilenetv3_s mambavision_t; do
  python train.py --model $M --fold 0 --seed 1 --epochs 1 --limit-train 900 --limit-val 450 \
      --data /data/NCT-CRC-HE-100K --ext /data/CRC-VAL-HE-7K --out runs
done
```

What to check before moving on:

- **Errors:** nothing crashes.
- **MambaVision:** `mambavision_t` loads. If not, `mamba-ssm` did not build; check that the CUDA toolkit matches your PyTorch.
- **Outputs:** each `runs_smoke/*/f0_s1/` folder contains `metrics.json`.
- **Export:**
  ```bash
  python scripts/export_onnx.py --model micropathmamba --ckpt runs_smoke/micropathmamba/f0_s1/best.pt --out deploy/smoke.onnx
  ```
  It must print `dynamic/control-flow ops: none`.

**Send me anything that fails.** The PyTorch code compiles, but it has never run on a GPU.

## Phase 1: first real numbers (≈ 10–14 GPU hours, fold 0, seed 1)

```bash
D="--data /data/NCT-CRC-HE-100K --ext /data/CRC-VAL-HE-7K --fold 0 --seed 1"
python train.py --model mambavision_t $D                    # teacher
python train.py --model mobilenetv3_s $D                    # MCU baseline
python train.py --model micropathmamba_cnn $D               # ablation without SSM
python train.py --model micropathmamba $D                   # student, no distillation
python train.py --model micropathmamba $D --teacher mambavision_t --teacher-ckpt runs/mambavision_t/f0_s1/best.pt
python scripts/complexity.py --models micropathmamba micropathmamba_cnn mambavision_t mobilenetv3_s
python scripts/fill_manuscript.py
```

**Decision point.** Compare the student with and without distillation, and the student against the no-SSM ablation, on the external 7K set:

- **If distillation and the SSM blocks each help**, continue to Phase 2.
- **If they don't help**, send me `paper/results_summary.md` before spending more GPU time. We may need a larger student (`micropathmamba_w15`) or a different distillation temperature.

## Phase 2: full benchmark (≈ 80–120 GPU hours, can run over several nights)

```bash
bash run_all.sh        # edit DATA/EXT paths at the top; comment out runs you already have
```

If time is short, run seeds 2–3 only for the four models that matter most:

- the best Mamba teacher;
- the distilled student;
- MobileNetV3-Small;
- ConvNeXt V2-T.

Everything else can stay at seed 1. The `runs` column in Table 1 shows readers how many runs each mean is based on.

## Phase 3: STM32N6 (≈ 1–2 days with the board)

1. Export and quantize the student, and evaluate the INT8 model on the host. The commands are in `run_all.sh` under "Export + INT8".
2. Repeat the export and quantization for the on-device baselines (`micropathmamba_cnn`, MobileNetV3-Small,
   MobileNetV4-Conv-S) and the Tier-B models (MambaVision-T, VMamba-T, MobileNetV4-Conv-M). The commands are in
   `run_all.sh` under "On-device baselines" and "Tier B". Set `RUNS=` to the folder that holds the checkpoints
   (for example the synced Google Drive folder) if they are not in `runs/`.
3. Run the ST Edge AI analyse / generate / validate steps and the energy measurement in `stm32/README.md`.
4. Copy `results_template/stm32_measurements.json` to `results/stm32_measurements.json` and type in the measured values. Leave `null` for anything you have not measured.
5. Run `python scripts/fill_manuscript.py` again.

## What to send me after each phase

1. **`paper/results_summary.md`** (generated). This is enough for me to write the Results and Discussion text.
2. **`results/stats/`**: the summary, bootstrap and McNemar CSVs.
3. **Confusion matrix:** `results/student_int8/confusion_matrix.png`.
4. **Grad-CAM images:** any you produce.
5. **ST Edge AI reports:** for the deployability text, especially the error message if a Mamba teacher fails.

I will then:

- **Results:** write Sections 4–6 from the real numbers;
- **Figures:** produce Figure 1 (architecture) and the result figures;
- **Abstract:** adjust its claims to what the data actually shows.

---

## Figures, statistics and supplementary tables (maximum evidence for the journal)

Three scripts produce every figure as a vector PDF (for LaTeX) and a 300 dpi PNG (for Word), the numbers
behind each figure as CSV in `results/analysis/`, and supplementary LaTeX tables in `paper/tables/supp_*.tex`.
Each writes a `.tex` file of ready-made `figure` environments (`\input{figures/make_figures_results.tex}` etc.);
figures that do not exist yet are skipped, so the manuscript always compiles. Re-run them after every phase:
anything whose inputs are missing is listed under "Not produced yet" in `paper/figures/FIGURES.md`.

| Script | Needs | Produces |
|---|---|---|
| `scripts/model_figures.py` | nothing (CPU, ~1 min) | **M1** SSD matrix form = selective scan (error vs length, float32/64, decay and mixing matrices) · **M2** student parameter/MAC breakdown · **M3** ONNX operator inventory of the student and the on-device baselines (no Loop/Scan/CumSum) · **M4** params vs GMACs with the 4.2 MB budget · `supp_model_complexity.tex` |
| `scripts/make_figures.py` | `runs/`, optionally `results/complexity.csv`, `results/*_int8/`, `results/stm32_measurements.json` | 19 figures, below, plus `supp_full_metrics`, `supp_student_per_class` (bootstrap CIs), `supp_stats_vs_student`, `supp_calibration`, `supp_int8` |
| `scripts/analyze_model.py` | checkpoints + CRC-VAL-HE-7K (GPU recommended; runs in the Kaggle notebook) | **A1** Grad-CAM per class (student before/after SSM, teacher, baselines) · **A2** t-SNE + silhouette + 5-NN accuracy · **A3** SSM token-mixing maps and mixing distance · **A4** robustness to stain (HED), blur, JPEG, noise, brightness, contrast (+ NONORM set with `--nonorm`) · **A5** most confident errors |

`make_figures.py` figures:

| # | Figure | Evidence it gives reviewers |
|---|---|---|
| 01 | Class distribution, internal vs external | why balanced accuracy / macro-F1 are reported |
| 02 | External accuracy, macro-F1, MCC of every model, every run | main Tier-A result with run-to-run spread |
| 03 | Internal CV vs external accuracy | size of the domain shift (patch-level CV is optimistic) |
| 04 | Accuracy vs params / GMACs / GPU latency + Pareto front | efficiency claim |
| 05 | Confusion matrices: student, teacher, best baselines, INT8 student | where errors are |
| 06 | Per-class F1 heatmap, all models | class-level comparison |
| 07 | ROC and PR curves per class, macro-ROC comparison | threshold-free performance |
| 08 | Reliability diagrams before/after temperature scaling | calibration (clinical trust) |
| 09 | ECE raw vs temperature-scaled, all models | calibration across models |
| 10 | Accuracy–coverage (refer least-confident patches) + confidence histograms | selective prediction / triage use |
| 11 | Training curves (mean, min–max over runs) | convergence, no over-fitting |
| 12 | Student ablation: scratch, no SSM, no KD, KD | each design choice helps (or not) |
| 13 | Paired Δaccuracy vs student, bootstrap CI, Holm-McNemar | significance of every comparison |
| 14 | All-pairs McNemar matrix (Holm) | full significance picture |
| 15 | Critical-difference diagram (Friedman + Nemenyi over matched runs) | ranking with multiple-comparison control |
| 16 | Top-10 confusions, student vs teacher | error analysis |
| 17 | INT8 vs FP32: per-class recall, Δaccuracy of every deployed model, confidence agreement | quantisation cost |
| 18 | STM32 memory vs 4.2 MB, NPU vs CPU-fallback epochs, fallback operators | Tier-B deployability (failures are results) |
| 19 | On-board latency, energy, accuracy–latency trade-off | Tier-C on-device result |

To check the layout before any run exists: `python scripts/make_demo_runs.py && python scripts/make_figures.py --demo`
writes `figures_demo/` from **synthetic** predictions. Every demo figure is stamped "SYNTHETIC DEMO – NOT RESULTS";
never put them in the paper.
