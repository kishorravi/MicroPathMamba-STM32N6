#!/usr/bin/env bash
# INT8 accuracy of every student variant (no GPU needed; runs on the Mac / CPU).
# For each trained checkpoint: FP32 ONNX, then two INT8 builds with the same QDQ per-channel recipe and
# calibration fold as the deployed student:
#   *_int8_decayfp   decay sub-graph kept in float (CPU fallback on the N6)
#   *_int8_npudecay  linear decay exponent + Clip, all INT8 (every op on the NPU)
# and evaluates both on CRC-VAL-HE-7K. Results: results_v2/int8/<model>_f<F>_s<S>_<variant>/metrics.json
#   RUNS=runs_v2 EXT=CRC-VAL-HE-7K CELLS="0:1 0:2 0:3" bash scripts/ablation_int8.sh
set -uo pipefail
FOLDS=${FOLDS:-folds.csv}; RUNS=${RUNS:-runs_v2}; EXT=${EXT:-CRC-VAL-HE-7K}; OUT=${OUT:-results_v2/int8}; CELLS=${CELLS:-"0:1"}
MODELS=${MODELS:-"micropathmamba micropathmamba_cnn micropathmamba_b1 micropathmamba_n4 micropathmamba_n8 \
micropathmamba_n32 micropathmamba_h2 micropathmamba_h8 micropathmamba_causal micropathmamba_nodecay micropathmamba_attn"}
mkdir -p deploy/ablations
for cell in $CELLS; do F=${cell%%:*}; S=${cell##*:}
  for M in $MODELS; do
    CK="$RUNS/$M/f${F}_s${S}/best.pt"; [ -f "$CK" ] || { echo "skip $M f$F s$S (no checkpoint)"; continue; }
    B=deploy/ablations/${M}_f${F}_s${S}
    python scripts/export_onnx.py --model $M --ckpt "$CK" --out ${B}_fp32.onnx || { echo "$M export failed"; continue; }
    # FP32 ONNX on the same images: separates export effects from quantisation effects
    [ -n "${FP32_ONNX:-}" ] && python evaluate.py --onnx ${B}_fp32.onnx --data "$EXT" --out $OUT/${M}_f${F}_s${S}_fp32onnx
    python scripts/quantize_onnx.py --fp32 ${B}_fp32.onnx --out ${B}_int8_decayfp.onnx --folds "$FOLDS" --fold $F --keep-decay-float
    python evaluate.py --onnx ${B}_int8_decayfp.onnx --data "$EXT" --out $OUT/${M}_f${F}_s${S}_decayfp
    # the linear/NPU decay path only exists for the SSD mixer (no decay in cnn / nodecay / attn)
    case $M in *_cnn|*_nodecay|*_attn) continue ;; esac
    python scripts/export_onnx.py --model $M --ckpt "$CK" --out ${B}_lin_fp32.onnx --decay-mode linear
    python scripts/quantize_onnx.py --fp32 ${B}_lin_fp32.onnx --out ${B}_int8_npudecay.onnx --folds "$FOLDS" --fold $F --npu-decay
    python evaluate.py --onnx ${B}_int8_npudecay.onnx --data "$EXT" --out $OUT/${M}_f${F}_s${S}_npudecay
  done
done
