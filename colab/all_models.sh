#!/usr/bin/env bash
# Second centre, all trained models: Swin-T and ResNet-50, and the multi-seed runs at the scales that were still missing.
# Run in a Colab terminal from the repository folder, after Drive is mounted. Evaluation only; finished models are skipped.
# SKIP_NEW=1 leaves out Swin-T and ResNet-50 (they are slow without a GPU).
set -euo pipefail
R=/content/drive/MyDrive/MicroPathMamba; D=/content/tiles; O=$R/second_centre
HF=https://huggingface.co/datasets/Path2AI/STARC-9/resolve/main/Validation_data
python -c "import timm" 2>/dev/null || pip install -q timm
get() { [ -d "$D/$1" ] || { mkdir -p "$D"; curl -fsSL --retry 5 -C - -o "$D/$1.zip" "$HF/$2" && mkdir -p "$D/$1.tmp" && unzip -q "$D/$1.zip" -d "$D/$1.tmp" && mv "$D/$1.tmp" "$D/$1"; }; }
get stanford STANFORD-CRC-HE-VAL-SMALL-NORMALIZED.zip & get tcga CURATED-TCGA-CRC-HE-VAL-20K-NORMALIZED.zip & wait
S=$(dirname "$(dirname "$(find $D/stanford -name '*.png' | head -1)")"); T=$(dirname "$(dirname "$(find $D/tcga -name '*.png' | head -1)")")
for k in stanford tcga; do mkdir -p /content/pred/$k; for v in resize scale; do mkdir -p $O/$k/$v; ln -sfn $O/$k/$v /content/pred/$k/$v; done; done
new=(); for m in swin_t resnet50; do p=$(find -L $R /content/drive/MyDrive -maxdepth 5 -path "*$m/f0_s1/best.pt" 2>/dev/null | head -1 || true); echo "$m: ${p:-NOT FOUND}"; if [ -n "$p" ]; then new+=(--model "$m=$p"); fi; done
runs() { args=(); for m in "$@"; do for f in 0 1 2; do for s in 1 2 3; do p=$R/runs_v2/$m/f${f}_s$s/best.pt; if [ -f "$p" ]; then args+=(--model "${m}_f${f}_s$s@$m=$p"); fi; done; done; done; }
nproc; free -g | sed -n 2p; nvidia-smi -L 2>/dev/null || true
if nvidia-smi -L >/dev/null 2>&1; then fast=(--bs 256); else fast=(--bs 32 --threads "$(nproc)"); grep -q avx512_bf16 /proc/cpuinfo && fast+=(--bf16); fi; echo "options: ${fast[*]}"
P="python scripts/predict_second_centre.py --strict ${fast[*]}"
all() { python scripts/second_centre_all.py --stanford /content/pred/stanford --tcga /content/pred/tcga --out $O/all_models.json --reps "${1:-2000}"; }
if [ -z "${SKIP_NEW:-}" ]; then for v in resize scale; do
  $P --root "$S" --out /content/pred/stanford --view $v "${new[@]}"
  $P --root "$T" --out /content/pred/tcga --view $v "${new[@]}"
done; all; echo NEW MODELS DONE; fi
# the student/CNN pairs first, then the lightweight baselines
runs micropathmamba micropathmamba_cnn; $P --root "$T" --out /content/pred/tcga --view scale "${args[@]}"
all; echo PAIRS DONE
runs efficientnet_lite0 mobilenetv4_s repvit_m0_9
$P --root "$T" --out /content/pred/tcga --view resize "${args[@]}"
$P --root "$S" --out /content/pred/stanford --view scale "${args[@]}"
$P --root "$T" --out /content/pred/tcga --view scale "${args[@]}"
python scripts/second_centre_all.py --stanford /content/pred/stanford --tcga /content/pred/tcga --out $O/all_models.json
echo ALL DONE
