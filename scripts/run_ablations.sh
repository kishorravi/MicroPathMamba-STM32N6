#!/usr/bin/env bash
# Nine-run protocol (3 folds x 3 seeds) for the key small models, and the SSD-mixer ablations.
# Uses train_pack.py: one data pipeline per (fold, seed) cell, several models stepped on the same batches.
# Everything goes to a separate run root ($RUNS, default runs_v2) so the earlier train.py runs stay as they are.
#
#   PHASE=probe bash scripts/run_ablations.sh        # 1 epoch of pack A + pack B: measures s/epoch per pack
#   PHASE=1 bash scripts/run_ablations.sh            # fold 0 x seeds 1-3: packs A, B, C  (9 packs)
#   PHASE=2 bash scripts/run_ablations.sh            # folds 1-2 x seeds 1-3: pack A       (6 packs)
#   PHASE=3 bash scripts/run_ablations.sh            # folds 1-2 x seeds 1-3: packs B, C   (12 packs, optional)
#   CELLS="0:2 1:1" PACKS="A" bash scripts/run_ablations.sh   # any subset, fold:seed pairs
#
# Every pack is resumable (DEADLINE=<unix time> makes it stop cleanly and exit 75; rerun to continue),
# and finished models are skipped, so a phase can be split across Colab / Kaggle sessions.
set -uo pipefail
DATA=${DATA:-NCT-CRC-HE-100K}; EXT=${EXT:-CRC-VAL-HE-7K}; RUNS=${RUNS:-runs_v2}
WORKERS=${WORKERS:-$(nproc)}; DEADLINE=${DEADLINE:-0}; PHASE=${PHASE:-1}

# A: student, its no-SSM ablation and the three strongest small baselines (nine-run comparison)
# B, C: one-axis SSD-mixer ablations; each pairs with the student trained in A on the same cell
declare -A PACK=(
  [A]="micropathmamba micropathmamba_cnn efficientnet_lite0 mobilenetv4_s repvit_m0_9"
  [B]="micropathmamba_b1 micropathmamba_n4 micropathmamba_n8 micropathmamba_n32 micropathmamba_h2"
  [C]="micropathmamba_h8 micropathmamba_causal micropathmamba_nodecay micropathmamba_attn"
  # A split over two GPUs; same batches and init as A (both depend on the seed only)
  [A1]="micropathmamba micropathmamba_cnn efficientnet_lite0"
  [A2]="mobilenetv4_s repvit_m0_9"
)
case "$PHASE" in
  probe) CELLS=${CELLS:-"0:1"}; PACKS=${PACKS:-"A B"} ;;
  1)     CELLS=${CELLS:-"0:1 0:2 0:3"}; PACKS=${PACKS:-"A B C"} ;;
  2)     CELLS=${CELLS:-"1:1 1:2 1:3 2:1 2:2 2:3"}; PACKS=${PACKS:-"A"} ;;
  3)     CELLS=${CELLS:-"1:1 1:2 1:3 2:1 2:2 2:3"}; PACKS=${PACKS:-"B C"} ;;
  *)     CELLS=${CELLS:?set CELLS}; PACKS=${PACKS:?set PACKS} ;;
esac
EXTRA=(); [ "$PHASE" = probe ] && EXTRA=(--epochs 1) && RUNS=${RUNS}_probe

for cell in $CELLS; do
  F=${cell%%:*}; S=${cell##*:}
  for P in $PACKS; do
    echo "=== pack $P fold $F seed $S: ${PACK[$P]}"
    python train_pack.py --models ${PACK[$P]} --fold $F --seed $S --data "$DATA" --ext "$EXT" \
        --out "$RUNS" --workers "$WORKERS" --deadline "$DEADLINE" "${EXTRA[@]}" ${TRAIN_ARGS:-}
    rc=$?
    if [ $rc -eq 75 ]; then echo "time budget reached; rerun the same command to resume"; exit 75; fi
    if [ $rc -ne 0 ]; then echo "pack $P f$F s$S failed (exit $rc)"; exit $rc; fi
  done
done
exit 0
