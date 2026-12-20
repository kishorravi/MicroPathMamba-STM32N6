#!/usr/bin/env bash
# Colab launcher for the ablation chain (seed-1 packs B+C fold 0, pack A folds 1-2, then seed 2 fold 0).
# Waits for the Tier A notebook's data/folds and for any running train.py to finish, so the GPU is not shared.
set -u
SRC=/content/MicroPathMamba-STM32N6
R=/content/drive/MyDrive/MicroPathMamba/runs_v2
while [ ! -f $SRC/folds.csv ]; do sleep 60; done
sleep 180
while pgrep -f "python train[.]py" >/dev/null; do sleep 120; done
cd /content
test -d MPM-ablations || git clone -q --branch claude/project-thread-jjj7f8 https://github.com/kishorravi/MicroPathMamba-STM32N6.git MPM-ablations
cd MPM-ablations && git pull -q --ff-only || true
cp $SRC/folds.csv .
echo SETUP_DONE $(date)
export PHASE=custom RUNS=$R WORKERS=$(nproc) DEADLINE=$(( $(date +%s) + 82800 ))
export DATA=/content/data/NCT-CRC-HE-100K EXT=/content/data/CRC-VAL-HE-7K
CELLS=0:1 PACKS="B C" bash scripts/run_ablations.sh || exit 1
CELLS="1:1 2:1" PACKS=A bash scripts/run_ablations.sh || exit 1
CELLS=0:2 PACKS="A B C" bash scripts/run_ablations.sh || exit 1
echo ALL_DONE $(date)
