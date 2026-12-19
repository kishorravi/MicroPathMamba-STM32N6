# Closing the three contribution gaps

Status on 2026-12-18. Numbers come from the phase-1 Kaggle runs (fold 0, seed 1; `phase1-results/`) and
the Tier-B ST Edge AI Core v4.0.1 analysis of the random-weight graphs (`AIStudio/tierB/`).
Each section ends with what is established, what is still open, and the exact command that closes it.

---

## 1. Mathematical contribution: what is new in the bidirectional SSD matrix form

### 1.1 What is *not* new (say so in the paper)

| Prior work | What it already contains |
|---|---|
| Mamba-2 / SSD (Dao & Gu, ICML 2024) | Causal selective SSM = masked matrix `(L ∘ C Bᵀ) X` with `L_ij = exp(c_i − c_j)` for `i ≥ j`. Our causal case is exactly this. |
| Hydra (Hwang, Lahoti, Puduppully, Dao & Gu, NeurIPS 2024) | Bidirectional SSM as a *quasiseparable* matrix mixer: forward SS + flipped SS + diagonal. Our matrix is the special case where both directions share `B, C, Δ, A` and the diagonal is `C_iᵀB_iΔ_i`. |
| LION (Afzal et al., NeurIPS 2025) | Bidirectional linear attention with a *selective* mask built as `tril(exp(segsum)) + triu(exp(segsum)) − I`. Its LION-S mask is numerically the same matrix as our `exp(−|c_i − c_j|)` (checked in `tests/test_ssd_properties.py`, P0). For a fixed decay LION-D already writes `λ^{|i−j|}`. |
| VSSD (Shi et al., 2024) | Non-causal SSD for vision, but by *discarding* the decay magnitudes. Different trade-off: it drops the structure we keep. |

So Proposition 1 (forward + backward scan = one masked matrix) is a known identity. Presenting it as the
contribution will not survive review. It should be cited as a consequence of SSD/Hydra/LION.

### 1.2 What can be claimed, with proofs and tests in the repository

All five are checked numerically by `python tests/test_ssd_properties.py` (NumPy only).

**P1. Mask-free, overflow-free closed form.** Standard SSD code evaluates `exp(segsum)` and must mask the
upper triangle with −∞ *before* the exponential (a `Where`/`masked_fill`), because `c_i − c_j > 0` there.
With `Δ ≤ 0.5`, `|A| ≤ 16`, `L = 49` that argument reaches ~200, so exponentiating first and masking
afterwards overflows in FP32 (and FP16) and gives `inf · 0 = NaN`. Writing the bidirectional mask as
`exp(−|c_i − c_j|)` removes the mask, the `Where` op and the overflow: every argument is ≤ 0 and every
entry lies in (0, 1]. This is what lets the graph compile statically. Small, but true and checkable.

**P2. The mask is the correlation matrix of an AR(1) process driven by the scan's own decays.**
With `ρ_k = exp(−|c_{k+1} − c_k|) = a_{k+1} = exp(Δ_{k+1}A)`:
* `M` is symmetric positive definite (exponential kernel on strictly ordered points);
* `det M = Π_t (1 − a_t²)`;
* `M⁻¹` is tridiagonal with a closed form (verified in the test);
* if `C = B` (tied generators), `M ∘ C Cᵀ` is PSD (Schur product), i.e. the mixer is a kernel smoother.

This gives the bidirectional selective SSM an interpretation that none of the cited papers state:
*the positional part of the mixer is the correlation matrix of the non-stationary AR(1) process whose
coefficients are the input-dependent decays.* It also explains what the learned `A` does: large `|A|`
means short correlation length.

**P3. INT8 turns the global mixer into a data-dependent local window.** Because `c` is monotone,
quantising `M` with step `s` sets to zero *exactly* the entries with `|c_i − c_j| > ln(2/s)` (6.24 for
uint8-equivalent range), and what survives is one contiguous band per row. At the initial `A` values
(1, 6, 11, 16) the four heads keep windows of about 42, 9, 5 and 4 of 49 tokens; 15 %, 81 %, 89 % and
92 % of the mask becomes exactly zero (`tests/test_ssd_properties.py`, P3). On a trained checkpoint,
measure it with `scripts/ssd_int8_window.py`. This is a mechanistic prediction of *why* the fully INT8
student may lose accuracy against the "decay in FP" variant, which the Tier-C table already has a row for.

**P4. Static ranges.** `0 ≤ |c_i − c_j| ≤ (L−1)·Δ_max·|A|_max` and `M ∈ (0, 1]` for any input, so the
quantisation ranges of the decay sub-graph are known before calibration.

**P5. The decay exponent is a linear map with a constant matrix.** `|c_i − c_j| = Σ_k W_{k,(i,j)} Δ_k|A|`
with `W_{k,(i,j)} = 1[min(i,j) < k ≤ max(i,j)]`. So the whole exponent is one MatMul whose second input
is constant (the case the Neural-ART maps to hardware), followed by a Clip at 6.24 (values beyond it are
0 in INT8 anyway). No Sub, no Abs. Implemented as `SSDMixer.decay_mode = "linear"`
(`scripts/export_onnx.py --decay-mode linear`); identical to the `abs` form to 6e-8 before clipping and
to 2e-4 relative after clipping, on random weights. With the Clip range pinned in calibration
(`quantize_onnx.py --npu-decay`) the INT8 step of the exponent is 0.024 instead of 0.72.

### 1.3 Recommended framing

> "We do not propose a new sequence mixer. The weight-tied bidirectional SSD matrix we use is a special
> case of Hydra's quasiseparable mixer and equals LION-S's selective mask. Our contribution is a
> deployment-oriented analysis of this matrix: a mask-free closed form with bounded arguments (P1, P4),
> its identification as an AR(1) correlation matrix (P2), an exact characterisation of what INT8 does to
> it (P3), and a rewrite whose exponent is a constant-weight MatMul that an NPU compiler can map (P5)."

### 1.4 Honest-reporting issue found while checking this

The current manuscript says the mixer uses "only MatMul / Mul / Sub / Abs / Exp, which an NPU compiler
can schedule". The v4.0.1 analyze report of the student says otherwise: 28 of 128 epochs are software,
and they are exactly the SSD core of both blocks (`Sub/Abs/Mul/Exp` in **float** on the Cortex-M55, plus
the two data-dependent MatMuls, which ST maps to HW only when the second operand is constant). Only
96 epochs (75 %) are HW. Fix the text now; then re-analyse with `--npu-decay` / `--decay-mode linear`
(`stm32/README.md` §2.0). The data-dependent `C Bᵀ` and `mask · (ΔX)` MatMuls will still be on the CPU;
report that as a result.

---

## 2. Hardware contribution: from compilation to measured on-board inference

> **Update 2026-12-19: no board is available.** The paper now reports Tier B/C as compiler-level analysis
> only (memory, NPU/CPU operator mapping, host-side INT8 accuracy). On-board latency, energy and board/host
> agreement are stated as future work in the abstract, contributions, methods and limitations. The scripts
> below stay in the repository for when hardware is available. One way to get *real* on-board latency
> without owning a board: ST Edge AI Developer Cloud benchmarks models on STM32N6570-DK boards in ST's
> board farm. It reports inference time and memory, but not energy. If you use it, label the numbers
> "Developer Cloud board farm" and record the tool version.

### 2.1 Where the project stands

| Item | Status |
|---|---|
| `stedgeai analyze` on all models (v4.0.1) | Done, but on **random-weight, synthetically calibrated** graphs (`export_arch.py`). Memory and op mapping are valid; accuracy is not. |
| Trained-weight INT8 student | Not exported yet (`best.pt` files are on Kaggle, not in the project folder). |
| On-board latency / energy / board accuracy | Not measured. Every Tier-C cell is still `\XX`. |

### 2.2 What is now in the repository

| Step | Tool |
|---|---|
| Real-data validation file (class-stratified 7K subset, same preprocessing as `evaluate.py`, one-hot labels) | `scripts/make_stm32_valset.py` |
| Flash + on-target validate (commands checked against the installed v4.0 docs) | `stm32/README.md` §2.2 |
| Latency mean/min/max/SD, cycles, board accuracy / F1 / MCC, board-vs-host agreement, merged into `results/stm32_measurements.json` | `scripts/parse_stm32_validate.py` |
| Energy firmware loop (idle / 100 inferences with GPIO marker / idle, DWT latency cross-check) | `stm32/energy_loop.c` |
| Energy per inference (gross and idle-subtracted) from a STLINK-V3PWR / LPM01A trace | `scripts/energy_from_trace.py` |
| NPU-mappable decay (QDQ around decay ops; constant-MatMul exponent) | `quantize_onnx.py --npu-decay`, `export_onnx.py --decay-mode linear` |

The parsers were tested on synthetic logs and traces only. They have not seen a real board log yet; the
regular expressions follow the report format printed in the v4.0 documentation.

### 2.3 What only you can do

These need the STM32N6570-DK on your desk and cannot be done from the cloud:

1. Copy `runs/micropathmamba*/f0_s1/best.pt` from Kaggle, export and quantise (three variants).
2. `n6_loader.py` + `stedgeai validate --mode target -vi deploy/stm32_val_1000.npz`.
3. Energy trace with the power probe.

Report every number together with the ST Edge AI Core version (4.0.1-20581), the Neural-ART compiler
version (atonn 1.1.3), CPU/NPU clocks and the memory placement (weights in xSPI2 octo-flash, activations
in npuRAM3-5 + cpuRAM2). Note the October 2026 ST forum report of a v4.0.1 network whose NPU output did
not match its INT8 reference: the board-vs-host agreement column is the guard against that.

---

## 3. Scientific contribution: why KD (94.85 %) is below no-KD (95.79 %)

Source: `python scripts/kd_diagnostics.py --runs phase1-results/runs` (fold 0, seed 1).

### 3.1 The gap is real for this seed, but it is one class

| | Value |
|---|---|
| External accuracy, no-KD vs KD | 95.79 % vs 94.85 % (paired difference +0.95 pp, bootstrap 95 % CI 0.53 to 1.39 pp) |
| Discordant patches | 156 only no-KD right, 88 only KD right; exact McNemar p = 1.6e-5 |
| Same test **without ADI** | +0.17 pp, p = 0.46 (no difference) |
| ADI recall (teacher / no-KD / KD) | 99.3 % / 95.4 % / 91.1 % |
| ADI → MUS errors (teacher / no-KD / KD) | 6 / 30 / 95 |

Removing any other class leaves the gap significant; removing ADI removes it. The KD student's extra
errors are a single failure mode: 95 external adipose patches called muscle. On those 95 patches the
teacher is confident and right (mean P(ADI) = 0.82, P(MUS) = 0.07), yet the KD student puts 0.65 on MUS.
21 of the no-KD student's 30 ADI→MUS errors are the same patches, so it is a fragile region of the
*student's* decision boundary that distillation moved the wrong way, not an error copied from the teacher.

### 3.2 Distillation did not make the student more teacher-like

| External set | no-KD | KD |
|---|---|---|
| Top-1 agreement with teacher | 95.5 % | 94.4 % |
| KL(teacher ‖ student) | 0.094 | 0.105 |
| Wrong where the teacher is right | 2.9 % | 3.9 % |
| Repeats the teacher's wrong label | 41 % | 38 % |

If KD had worked, all four rows would move toward the teacher. They move away from it.

### 3.3 Four confounds in the current recipe (each testable)

1. **Early stopping truncated the KD run.** Both runs use a 30-epoch one-cycle schedule with patience 8
   on validation NLL. The KD student's `best.pt` is from epoch 18 (stopped at 26); the no-KD student's
   from epoch 26 (ran all 30). Validation NLL is a biased criterion under KD: the T = 4 objective makes
   the student less confident, so its NLL (0.122 vs 0.099) plateaus early while accuracy still rises.
   The two students are therefore compared at different points of the learning-rate schedule.
2. **The teacher checkpoint is also early and is not better in-distribution.** MambaVision-T stopped at
   epoch 21 with `best.pt` from epoch 13. On the internal fold it is *worse* than the no-KD student
   (99.59 % vs 99.81 %). On the training distribution, where the distillation targets are computed, the
   student has little to learn from it; its 1.2 pp external advantage does not transfer through soft
   targets on training images.
3. **Soft targets are close to uniform.** The teacher was trained with label smoothing 0.1 (mean top-class
   probability 0.87 on 7K). At T = 4 its top class averages 0.26, against 0.11 for uniform, and α = 0.7
   puts 70 % of the loss on these targets. Label-smoothed teachers are known to be poorer distillation
   teachers because smoothing erases the inter-class similarity structure (Müller, Kornblith & Hinton,
   NeurIPS 2019).
4. **Single seed.** The gap is one fold and one seed. The McNemar test above measures patch-level noise
   only; seed-to-seed variation of the student on the 7K set is not yet known, and it is the noise that
   matters for "does KD help".

### 3.4 Ablation that settles it

`scripts/kd_ablation.sh`, in priority order (fold 0; ~2.6 GPU-h per student run, ~3 h for the teacher):

| Question | Runs | New `train.py` flags |
|---|---|---|
| Q1 Larger than seed noise? | no-KD and KD, seeds 2 and 3 | none |
| Q2 Early-stopping artefact? | both students, full 30 epochs, last checkpoint | `--patience 0 --select last` |
| Q3 Targets too soft? | KD with T ∈ {1, 2} × α ∈ {0.3, 0.5} | `--kd-T --kd-alpha` |
| Q4 Teacher the problem? | teacher with `--ls 0`, full schedule; then KD T = 2, α = 0.5 | `--ls 0` |

Run `scripts/kd_diagnostics.py --kd <run>` after each and check the "without ADI" line and the teacher
agreement table.

### 3.5 What to write in the meantime

Do not present KD as an improvement. With the current evidence the defensible statement is:

> "Logit distillation from MambaVision-T did not improve the student (external accuracy 94.85 % vs
> 95.79 % without distillation; McNemar p < 0.001 on one seed). The entire difference comes from adipose
> patches misclassified as muscle (95 vs 30), a failure the teacher does not show, and the distilled
> student agrees *less* with the teacher than the undistilled one. We trace this to [result of Q2–Q4]."

If Q1 shows the gap is within seed variation, report "no significant effect of distillation" over seeds,
and keep KD as a negative result. If a recipe from Q3/Q4 closes or reverses the gap, report the sweep,
not only the best setting.
