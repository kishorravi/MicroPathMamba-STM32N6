# Run plan for one month of Colab Pro+ ($50, 500 compute units)

The notebook is `colab/micropathmamba_colab.ipynb`. Pick the phases in its configuration cell (`RUN_PHASES`). Each phase leaves the paper in a complete state, so you can stop after any of them. After each phase, sync Drive to the Mac and run:

```bash
RUNS="$HOME/Google Drive/My Drive/MicroPathMamba/colab/runs"
python scripts/stats.py --runs "$RUNS" --ref micropathmamba_kd-mambavision_t
python scripts/fill_manuscript.py --runs "$RUNS"
```

Then recompile `paper/manuscript.tex`. Anything not run yet stays a red **XX**.

## Use the L4, not the A100

The A100 costs several times more units per hour than the L4. Third-party measurements give about 1.7 units/h for the L4 and between 5.4 and 15 units/h for the A100 40 GB. These models are small, and the 224 × 224 patches are read from disk, so the A100 is not several times faster. The whole plan below costs about 150 units on an L4. The same plan on an A100 would cost about 500 units or more.

Check the real rate once, under **Runtime > View resources**, and put it in `UNITS_PER_HOUR` in the notebook. The notebook writes the hours and units of every run to `units_ledger.csv` in Drive. After Phase P1, its last cell recomputes the estimate for every remaining phase from the measured hours.

## The phases

The unit figures assume an L4 at 2 units/h and 20 epochs per run. They include about 0.3 h of setup per session. The run hours are estimates until the ledger has real numbers.

| Phase | What runs | Runs | L4 hours | Units | Total so far | What the paper has if you stop here |
|---|---|---|---|---|---|---|
| **P0** smoke (`SMOKE = True`) | 1 epoch on 900 patches for MambaVision-T, VMamba-T, the student with and without KD, MobileNetV3-S. Downloads the data to Drive and builds the `mamba-ssm` wheel (first time only). | 5 | ~1.8 | ~4 | 4 | Nothing for the paper. It proves every model family runs before money is spent. |
| **P1** first numbers | Fold 0, seed 1: MambaVision-T, the student with KD, the student without KD, the student without SSM blocks, MobileNetV3-S, ConvNeXt V2-T | 6 | ~4.0 | ~8 | 12 | **Decision point** (see below). |
| **P2** key models, all folds | The same 6 models on folds 1 and 2, seed 1 | 12 | ~7.7 | ~15 | 27 | Main claims with mean ± SD over 3 folds: KD helps, the SSM blocks help, the student is close to the teacher. |
| **P3** on-device baselines | Folds 0 to 2, seed 1: MicroPathMamba-tiny (from-scratch ablation), MobileNetV4-Conv-S, MobileOne-S0, EfficientNet-Lite0, RepViT-M0.9, FastViT-T8 | 18 | ~8.7 | ~17 | 44 | Tier B and Tier C tables complete: the student against five modern MCU-class models. |
| **P4** rest of Tier A | Folds 0 to 2, seed 1: MambaVision-T2, MambaVision-S, VMamba-T, Swin-T, EfficientViT-B1, MobileNetV4-Conv-M, ResNet-50. Then set `RUN_EXPORTS = True` once for the Tier-B teacher ONNX exports and the GPU complexity table. | 21 | ~19.2 | ~38 | 82 | The full Tier-A benchmark (4 Mamba models against 6 baselines). |
| **P5** seeds 2 and 3 | The 6 key models from P1, all 3 folds | 36 | ~22.8 | ~46 | 128 | 9 runs (3 folds × 3 seeds) behind every main claim, paired by fold and seed. |
| **P6** stain robustness | Train on NCT-CRC-HE-100K-NONORM (fold 0, seeds 1 to 3): MambaVision-T, the distilled student, MobileNetV3-S, ConvNeXt V2-T. Test on CRC-VAL-HE-7K. Downloads 11 GB more data. | 12 | ~9.1 | ~18 | **~146** | Stain-robustness experiment. |

That leaves about 350 of the 500 units in reserve. Even if every run takes twice as long as estimated, the whole plan fits. The reserve also covers repeated runs, a disconnect in the middle of a run, and the wider student (`micropathmamba_w15`) if P1 shows that the 2.35 M student under-fits. The notebook will not start a new run once the ledger reaches `STOP_AT_UNITS` (470).

### Decision point after P1

Compare these on the external 7K set (`paper/results_summary.md`):

- the student with distillation against the student without it;
- the student against the no-SSM ablation (`micropathmamba_cnn`).

If both help, continue with P2. If not, stop and look at the numbers before spending more. Options then are a larger student or a different distillation temperature (see `EXPERIMENTS.md`).

### If you stop early

- **After P2:** a short paper is possible, but Tier A then has only one Mamba teacher.
- **After P4:** all three tiers are complete with 3 folds each. This is the minimum for a Q1 submission.
- **After P5 and P6:** the full protocol in `paper/manuscript.tex`.

If you skip P6, delete the stain-robustness sentence in "Datasets and evaluation protocol" in `paper/manuscript.tex`. If you skip P5, change the seed sentences there, in the abstract and in the contributions list to "seed 1".

## What a Q1 reviewer will check, and where it comes from

| Reviewer question | Covered by |
|---|---|
| Is the main result external, not just patch-level CV? | Every run tests on CRC-VAL-HE-7K, which comes from different patients. |
| Are the differences larger than the run-to-run noise? | P5: 3 folds × 3 seeds for every model in the main claims. `stats.py` gives mean ± SD, bootstrap 95 % CIs and McNemar tests against the distilled student. |
| Do distillation and the SSM blocks each help? | Ablations paired by fold and seed: student with and without KD, with and without SSM, and the from-scratch backbone (P1, P2, P3, P5). |
| Is the student better than existing MCU models? | Five modern on-device baselines plus MobileNetV3-S and MobileNetV4-Conv-M (P3, P4). |
| Is the teacher choice justified? | VMamba-T and MambaVision-T/T2/S on all 3 folds (P4). |
| Does it depend on stain normalisation? | P6. |
| Is the comparison fair? | One recipe for every model: 20 epochs, early stopping (patience 8), AdamW, one-cycle schedule, the same augmentation and the same folds. The fold file is stored once in Drive and reused. |
| Can it be reproduced? | The ledger records the code commit and GPU of every run. `environment.json` records the PyTorch version and whether the pure-PyTorch scan was used. The VMamba code is pinned to one commit. |

## What changed, and why

- **20 epochs instead of 30, for every model.** Pretrained models on NCT-CRC-HE-100K converge well within 20 epochs, and this saves a third of the compute. `train.py`, the Kaggle notebook and the manuscript now all say 20, so every run in the paper uses the same recipe.
- **`train.py --resume`.** It saves `last.pt` after every epoch and continues from it after a disconnect. A resumed run gives the same losses as one that was never interrupted, because the random-number state is saved too. `last.pt` is deleted when the run finishes.
- **Seeds 2 and 3 only for the key models.** The manuscript text now says so.

These options were considered and not used:

- **Caching the teacher's outputs** would save only about 0.2 h for each distilled run. Because the augmentation changes every epoch, it would also change the distillation method.
- **The A100** would cost several times more for the same plan.

## Optional: move the light runs to the free Kaggle GPU

If the real L4 rate turns out much higher than 2 units/h, set `OFFLOAD_LIGHT_TO_KAGGLE = True`. Colab then skips the runs that need no Mamba kernels and no teacher, and prints them as a `RUNS = [...]` list to paste into `kaggle/micropathmamba_kaggle.ipynb`. That saves about 35 units, mostly from P3 and P5. Kaggle gives about 30 free T4 hours a week. Its per-run zips go to `MicroPathMamba/runs/<date>/` in Drive. Unzip them into the same `runs/` folder on the Mac before running `stats.py`.

## Storage

The data needs about 24 GB in Drive (12 GB for NCT-CRC-HE-100K, 11 GB for NONORM, 0.8 GB for 7K). The checkpoints need about 5 GB more, because the Mamba teachers, Swin-T and ConvNeXt V2-T are 100 to 200 MB each. The free 15 GB of Drive is not enough, so a 100 GB Google One plan is needed (about $2 a month).
