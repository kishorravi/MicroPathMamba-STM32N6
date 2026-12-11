#!/usr/bin/env bash
# Full experiment plan. Run on Linux with an NVIDIA GPU (MambaVision/VMamba need mamba-ssm CUDA kernels).
# Edit the two dataset paths, then run sections one at a time; each run writes $RUNS/<model>/f<fold>_s<seed>/.
# RUNS can point at a synced Google Drive folder that holds the trained checkpoints, e.g.
#   RUNS="$HOME/Google Drive/My Drive/MicroPathMamba/runs" bash run_all.sh
set -euo pipefail
DATA=/data/NCT-CRC-HE-100K
EXT=/data/CRC-VAL-HE-7K
RUNS="${RUNS:-runs}"
SEEDS="1 2 3"; FOLDS="0 1 2"

python scripts/make_folds.py --data $DATA --out folds.csv --seed 123

# ---- Tier A: teachers and size-matched baselines (3 folds x 3 seeds) ----
for M in mambavision_t mambavision_t2 mambavision_s vmamba_t convnextv2_t swin_t efficientvit_b1 \
         mobilenetv4_m mobilenetv3_s resnet50; do
  for F in $FOLDS; do for S in $SEEDS; do
    python train.py --model $M --fold $F --seed $S --data $DATA --ext $EXT --out "$RUNS"
  done; done
done

# ---- Tier C: student from scratch, with distillation, and the ablations ----
TEACHER=mambavision_t   # replace with the best Tier-A Mamba teacher on the external set
for F in $FOLDS; do for S in $SEEDS; do
  python train.py --model micropathmamba --fold $F --seed $S --data $DATA --ext $EXT --out "$RUNS"
  python train.py --model micropathmamba_cnn --fold $F --seed $S --data $DATA --ext $EXT --out "$RUNS"    # no-SSM ablation
  python train.py --model micropathmamba_tiny --fold $F --seed $S --data $DATA --ext $EXT --out "$RUNS"   # from-scratch backbone
  # five lightweight on-device baselines: MobileNetV4-Conv-S, MobileOne-S0, EfficientNet-Lite0, RepViT-M0.9, FastViT-T8
  for M in mobilenetv4_s mobileone_s0 efficientnet_lite0 repvit_m0_9 fastvit_t8; do
    python train.py --model $M --fold $F --seed $S --data $DATA --ext $EXT --out "$RUNS"
  done
  python train.py --model micropathmamba --fold $F --seed $S --data $DATA --ext $EXT --out "$RUNS" \
      --teacher $TEACHER --teacher-ckpt "$RUNS/$TEACHER/f${F}_s${S}/best.pt"
done; done
# Only if Phase 1 shows the 2.35 M student under-fits (EXPERIMENTS.md): the 2.96 M wider student
# python train.py --model micropathmamba_w15 --fold 0 --seed 1 --data $DATA --ext $EXT --out "$RUNS" \
#     --teacher $TEACHER --teacher-ckpt "$RUNS/$TEACHER/f0_s1/best.pt"

# ---- Export + INT8 (fold 0, seed 1 model is the deployed one) ----
CK="$RUNS/micropathmamba_kd-$TEACHER/f0_s1/best.pt"
python scripts/export_onnx.py --model micropathmamba --ckpt "$CK" --out deploy/student_fp32.onnx
python scripts/quantize_onnx.py --fp32 deploy/student_fp32.onnx --out deploy/student_int8.onnx --fold 0
python scripts/quantize_onnx.py --fp32 deploy/student_fp32.onnx --out deploy/student_int8_decayfp.onnx --fold 0 --keep-decay-float
python evaluate.py --onnx deploy/student_int8.onnx --data $EXT --out results/student_int8
python evaluate.py --onnx deploy/student_int8_decayfp.onnx --data $EXT --out results/student_int8_decayfp

# On-device baselines for Table C (same QDQ per-channel scheme, same calibration fold)
for M in micropathmamba_cnn mobilenetv3_s mobilenetv4_s mobileone_s0 efficientnet_lite0 repvit_m0_9 fastvit_t8; do
  python scripts/export_onnx.py --model $M --ckpt "$RUNS/$M/f0_s1/best.pt" --out deploy/baselines/${M}_fp32.onnx
  python scripts/quantize_onnx.py --fp32 deploy/baselines/${M}_fp32.onnx --out deploy/baselines/${M}_int8.onnx --fold 0
  python evaluate.py --onnx deploy/baselines/${M}_int8.onnx --data $EXT --out results/${M}_int8
done

# ---- Tier B: exports for the deployability table (failures are results: record them) ----
for M in mambavision_t vmamba_t; do   # vmamba_t needs VMAMBA_REPO / VMAMBA_CFG exported as for training
  python scripts/export_teacher_onnx.py --model $M --ckpt "$RUNS/$M/f0_s1/best.pt" \
      --out deploy/teachers/${M}_fp32.onnx || { echo "$M export failed: record this in Table Deployability"; continue; }
  python scripts/quantize_onnx.py --fp32 deploy/teachers/${M}_fp32.onnx --out deploy/teachers/${M}_int8.onnx --fold 0 \
      || echo "$M INT8 quantization failed: record this in Table Deployability"
done
python scripts/export_onnx.py --model mobilenetv4_m --ckpt "$RUNS/mobilenetv4_m/f0_s1/best.pt" \
    --out deploy/baselines/mobilenetv4_m_fp32.onnx
python scripts/quantize_onnx.py --fp32 deploy/baselines/mobilenetv4_m_fp32.onnx \
    --out deploy/baselines/mobilenetv4_m_int8.onnx --fold 0
# The student and the on-device baselines' INT8 models for Tier B come from the sections above.
# Optional Tier-B probe of a true-attention Transformer (expected to hit unsupported Transpose/MatMul on the NPU):
# python train.py --model efficientformerv2_s0 --fold 0 --seed 1 --data $DATA --ext $EXT --out "$RUNS"
# python scripts/export_onnx.py --model efficientformerv2_s0 --ckpt "$RUNS/efficientformerv2_s0/f0_s1/best.pt" \
#     --out deploy/baselines/efficientformerv2_s0_fp32.onnx

# ---- Complexity and statistics ----
python scripts/complexity.py --models micropathmamba micropathmamba_cnn micropathmamba_tiny mambavision_t mambavision_t2 \
    mambavision_s vmamba_t convnextv2_t swin_t efficientvit_b1 mobilenetv4_m mobilenetv4_s mobilenetv3_s resnet50 \
    mobileone_s0 efficientnet_lite0 repvit_m0_9 fastvit_t8
python scripts/stats.py --runs "$RUNS" --ref micropathmamba_kd-$TEACHER
python scripts/fill_manuscript.py --runs "$RUNS"

# ---- Figures, statistical tests and supplementary tables (re-run after every phase) ----
python scripts/model_figures.py                       # architecture evidence: SSD proof, ONNX ops, MACs (no data)
python scripts/make_figures.py --runs "$RUNS"         # 19 result figures + supp tables + results/analysis/*.csv
STU="$RUNS/micropathmamba_kd-$TEACHER/f0_s1"
python scripts/analyze_model.py --data $EXT --preds "$STU/ext_preds.npz" \
    --models micropathmamba="$STU/best.pt" $TEACHER="$RUNS/$TEACHER/f0_s1/best.pt" \
             micropathmamba_cnn="$RUNS/micropathmamba_cnn/f0_s1/best.pt" mobilenetv3_s="$RUNS/mobilenetv3_s/f0_s1/best.pt" \
    --labels "MicroPathMamba (KD)" "$TEACHER" "MicroPathMamba-CNN" "MobileNetV3-S"
    # add --nonorm /data/NCT-CRC-HE-100K-NONORM for the stain-normalisation robustness row
# ---- Then follow stm32/README.md for on-board latency, energy and agreement ----
