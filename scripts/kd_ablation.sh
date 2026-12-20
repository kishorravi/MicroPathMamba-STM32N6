#!/usr/bin/env bash
# Knowledge-distillation investigation (fold 0). Run in priority order; each block answers one question.
# A student run is ~2.6 GPU-hours on a Kaggle P100/T4 (30 epochs x ~315 s); a MambaVision-T run is ~3 h.
# After each block:  python scripts/kd_diagnostics.py --runs runs --kd <run folder> --run f0_s<seed>
set -euo pipefail
DATA=${DATA:-NCT-CRC-HE-100K}; EXT=${EXT:-CRC-VAL-HE-7K}; F=0
T_CKPT=runs/mambavision_t/f${F}_s1/best.pt
common="--fold $F --data $DATA --ext $EXT"

# Q1. Is the 0.9 pp gap larger than seed-to-seed variation?  (4 student runs)
for s in 2 3; do
  python train.py --model micropathmamba $common --seed $s
  python train.py --model micropathmamba $common --seed $s --teacher mambavision_t --teacher-ckpt $T_CKPT
done

# Q2. Is it an early-stopping artefact?  The KD student's best.pt came from epoch 18 of a 30-epoch
#     one-cycle schedule (stopped at 26), the no-KD student's from epoch 26 (ran all 30).
#     Train both to the end and keep the last epoch.  (2 runs)
python train.py --model micropathmamba $common --seed 1 --patience 0 --select last --suffix _full
python train.py --model micropathmamba $common --seed 1 --patience 0 --select last --suffix _full \
  --teacher mambavision_t --teacher-ckpt $T_CKPT

# Q3. Are the soft targets too soft?  At T=4 the teacher's top class averages 0.26 (uniform = 0.11),
#     and alpha=0.7 leaves only 30% weight on the labels.  (4 runs)
for T in 1 2; do for A in 0.3 0.5; do
  python train.py --model micropathmamba $common --seed 1 --patience 0 --select last \
    --teacher mambavision_t --teacher-ckpt $T_CKPT --kd-T $T --kd-alpha $A --suffix _full_T${T}a${A}
done; done

# Q4. Is the teacher the problem?  It was trained with label smoothing 0.1 (known to erase the
#     inter-class information distillation relies on; Mueller et al., NeurIPS 2019) and its checkpoint
#     is from epoch 13, where it is *worse* than the no-KD student on the internal fold (99.59 vs 99.81%).
#     Retrain it without label smoothing for the full schedule, then distil again.  (1 teacher + 1 student)
python train.py --model mambavision_t $common --seed 1 --ls 0 --patience 0 --select last --suffix _ls0_full
python train.py --model micropathmamba $common --seed 1 --patience 0 --select last \
  --teacher mambavision_t --teacher-ckpt runs/mambavision_t_ls0_full/f${F}_s1/best.pt --kd-T 2 --kd-alpha 0.5 \
  --suffix _teacherls0_T2a0.5
