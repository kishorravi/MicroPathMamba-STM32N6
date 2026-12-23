#!/bin/bash
# Run the original selection scripts with your own paths.
#   bash provenance/calibration_selection/run_selection.sh <NCT-CRC-HE-100K> <CRC-VAL-HE-7K> <deploy dir> <work dir> [model ...]
# <deploy dir> must hold <model>_fp32.onnx and <model>_fp32_pre.onnx (release asset fp32_onnx.zip).
# The scripts hard-code the paths of the machine they ran on. This wrapper copies them to <work dir> and
# replaces only those paths; the originals are not changed.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
NCT=$(realpath "$1"); EXT=$(realpath "$2"); DEPLOY=$(realpath "$3"); mkdir -p "$4"; WORK=$(realpath "$4"); shift 4
MODELS=${*:-mobilenetv3_s mobilenetv4_s repvit_m0_9 efficientnet_lite0 mobileone_s0 fastvit_t8 micropathmamba_cnn micropathmamba micropathmamba_kd-mambavision_t}
python - "$REPO/provenance/folds/folds.csv.gz" "$NCT" "$WORK/folds.csv" <<'PY'
import sys
import pandas as pd
src, nct, out = sys.argv[1:]
f = pd.read_csv(src)
f["path"] = f.path.str.replace("/tmp/data/NCT-CRC-HE-100K", nct, regex=False)
f.to_csv(out, index=False)
PY
for s in prep prepval qexp select tiebreak; do
  sed -e "s#/tmp/kg3/MicroPathMamba-STM32N6/folds.csv#$WORK/folds.csv#g" -e "s#/tmp/data/CRC-VAL-HE-7K#$EXT#g" \
      -e "s#/tmp/q#$WORK#g" -e "s#/home/user/MicroPathMamba-STM32N6/deploy#$DEPLOY#g" \
      -e "s#/home/user/MicroPathMamba-STM32N6#$REPO#g" -e "s#f'deploy/#f'$DEPLOY/#g" "$HERE/$s.py" > "$WORK/$s.py"
done
mv "$WORK/select.py" "$WORK/run_select.py"   # the original name shadows the standard library module on some Pythons
cd "$WORK"
[ -f calib512.npy ] || python prep.py
[ -f val_sub.npz ] || python prepval.py
for m in $MODELS; do [ -f "sel_$m.json" ] || python run_select.py "$m"; done
python tiebreak.py $MODELS
