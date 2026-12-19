# Nine-run protocol and SSD-mixer ablations: code and costed plan

## What the code adds

| File | What it does |
|---|---|
| `models/micropathmamba.py` | `SSDMixer(mixer=..., direction=...)`: `ssd` (default), `nodecay` (same graph, decay mask = 1), `attn` (softmax self-attention in the mixer slot); `direction="causal"` keeps j <= i (one Mul by a constant mask). Defaults are bit-identical to the deployed student (checked: max diff 0.0 on the same weights). |
| `models/registry.py` | `ABLATIONS`: `micropathmamba_b1`, `_n4`, `_n8`, `_n32`, `_h2`, `_h8`, `_causal`, `_nodecay`, `_attn` (one axis changed each). |
| `train_pack.py` | Trains several small models on the same batches in one process. Same hyper-parameters as `train.py`; same output folders. |
| `scripts/run_ablations.sh` | Phases `probe`, `1`, `2`, `3` (below). Resumable, skips finished models. |
| `scripts/ablation_int8.sh` | FP32 ONNX, INT8 with float decay, INT8 all-NPU decay, 7K evaluation, for every variant checkpoint. CPU only. |
| `scripts/ablation_table.py` | Table: params, MMACs, ext. accuracy mean +- SD, paired delta vs the student, INT8 accuracy (CSV + LaTeX). |
| `tests/test_ablation_mixers.py` | Causal mask == sequential forward scan (rel. err 1.5e-16); every variant exports to ONNX with no Loop/Scan/CumSum/If/NonZero. |

## Why packing

Every small model trained at about 310 s/epoch on Kaggle, whatever its size (MicroPathMamba 315 s,
MobileNetV4-S 306 s, EfficientNet-Lite0 323 s, MobileNetV3-S 307 s). The 4-vCPU data pipeline is the
bottleneck, not the GPU. One pipeline feeding 4 to 5 small models costs much less than 4 to 5 separate
runs, and the models in a (fold, seed) cell see identical batches and identical initial weights, so the
comparisons are paired.

## Variants (all ONNX-exportable, static graph)

| Variant | Axis | Params (M) | MMACs |
|---|---|---|---|
| micropathmamba (deployed) | 2 blocks, N=16, 4 heads, bidirectional SSD | 2.349 | 306.2 |
| micropathmamba_cnn | 0 blocks | 1.918 | 284.4 |
| micropathmamba_b1 | 1 block | 2.134 | 295.3 |
| micropathmamba_n4 / n8 / n32 | state size | 2.341 / 2.344 / 2.359 | 305.8 / 305.9 / 306.8 |
| micropathmamba_h2 / h8 | heads | 2.348 / 2.350 | 306.2 / 306.3 |
| micropathmamba_causal | forward-only scan | 2.349 | 306.2 |
| micropathmamba_nodecay | SSD without decay | 2.349 | 306.2 |
| micropathmamba_attn | softmax attention | 2.379 | 307.9 |

MMACs count MatMul/Conv only (torch FlopCounterMode). The 49x49 decay element-wise ops are not
counted; they matter on the board, so board latency per variant is the real cost column.

## Packs

* A: micropathmamba, micropathmamba_cnn, efficientnet_lite0, mobilenetv4_s, repvit_m0_9 (nine-run comparison)
* B: b1, n4, n8, n32, h2
* C: h8, causal, nodecay, attn

## Costed plan (estimates; the probe replaces them with measured numbers)

| Phase | Runs | Where | Estimate |
|---|---|---|---|
| 0 probe | 1 epoch of packs A and B, fold 0 seed 1 | Colab A100 | ~0.5 h, ~5 units |
| 1 | packs A, B, C on fold 0 x seeds 1-3 (9 packs, 39 model-runs) | Colab A100 | ~9-13 h, ~90-125 units |
| 2 | pack A on folds 1-2 x seeds 1-3 (6 packs, 30 model-runs) | Kaggle after 26 Dec | ~4 h per pack on T4, ~24 h of the 30 h week |
| 3 | MambaVision-T teacher: fold 0 s2-3, folds 1-2 s1 (4 runs), the rest later | Kaggle | ~3-4 h per run |
| 4 (optional) | packs B, C on folds 1-2 (12 packs) | either | ~48 Kaggle h or ~150 units; skip unless reviewers ask |
| INT8 | all variant checkpoints, float-decay and all-NPU-decay builds | Mac CPU | ~4-6 h, no GPU |

Estimate basis: one small model alone is 2.6 h on Kaggle T4 (measured); a 5-model pack is assumed at
~1.5x that on T4 (GPU time starts to show above the data floor) and ~1.0-1.4 h on a 12-vCPU A100.

Priority if compute runs short: Phase 1 (gives the student, the no-SSM ablation and three baselines
3 seeds each, and every ablation 3 paired seeds), then Phase 2 (completes 3 folds x 3 seeds for the
key comparison), then the teacher seeds. Ablations on fold 0 x 3 seeds is a defensible protocol for
an architecture study; the nine-run grid is for the headline comparison.

## Notes

* New runs go to `runs_v2/`. The earlier `train.py` runs in `runs/` stay as they are; the paper's
  nine-run numbers should all come from `runs_v2/` so every cell uses the same pipeline.
* KD runs are not in the packs (`train_pack.py` has no teacher); the KD question is separate.
* FP32 vs INT8 decay needs no training: `ablation_int8.sh` builds both from each checkpoint.
* Board latency per variant needs no trained weights: architecture-only INT8 ONNX of each variant can
  go through the board farm now.

## Commands (Colab cell)

```bash
cd MicroPathMamba-STM32N6 && git checkout claude/project-thread-jjj7f8
export DATA=/content/data/NCT-CRC-HE-100K EXT=/content/data/CRC-VAL-HE-7K RUNS=/content/drive/MyDrive/MicroPathMamba/runs_v2
python scripts/make_folds.py --data $DATA --out folds.csv --seed 123     # same seed as before: same folds
PHASE=probe bash scripts/run_ablations.sh
DEADLINE=$(( $(date +%s) + 11*3600 )) PHASE=1 bash scripts/run_ablations.sh   # rerun after a disconnect
```
