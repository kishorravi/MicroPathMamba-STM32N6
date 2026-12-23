#!/usr/bin/env bash
# After second_centre_colab.ipynb: score the student/CNN pairs on Stanford tiles at the training magnification
# (exploratory; the pre-specified H1 uses the resized tiles). Run in the Colab terminal from the repository folder.
set -euo pipefail
R=/content/drive/MyDrive/MicroPathMamba; args=()
for f in 0 1 2; do for s in 1 2 3; do for m in micropathmamba micropathmamba_cnn; do
  p=$R/runs_v2/$m/f${f}_s$s/best.pt; if [ -f "$p" ]; then args+=(--model "${m}_f${f}_s$s@$m=$p"); fi
done; done; done
mkdir -p "$R/second_centre/stanford/scale" /content/pred/stanford
ln -sfn "$R/second_centre/stanford/scale" /content/pred/stanford/scale
python scripts/predict_second_centre.py --root /content/tiles/stanford/STANFORD-CRC-HE-VAL-SMALL --out /content/pred/stanford --view scale --bs 256 "${args[@]}"
