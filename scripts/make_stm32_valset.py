"""
Build a real-data validation file for on-board STM32N6 measurement with `stedgeai validate --mode target`.

Picks a class-stratified subset of CRC-VAL-HE-7K, applies exactly the evaluation preprocessing of
evaluate.py (resize, ImageNet normalisation), and writes an npz that ST Edge AI Core reads with -vi:
  x_test : (N, 3, 224, 224) float32 (or N, 224, 224, 3 with --layout nhwc)
  y_test : (N, 9) one-hot float32  -> `validate` then reports board accuracy and a confusion matrix
  paths  : the source patch of every row, so results can be traced back
  labels : (N,) int class index

python scripts/make_stm32_valset.py --ext CRC-VAL-HE-7K --n 1000 --out deploy/stm32_val_1000.npz

Size: each sample is 602 kB in float32. Over the default UART (921600 baud) that is ~6.5 s per sample,
so 1000 samples take ~2 h; use the USB-CDC link of the validation firmware (ST Edge AI Core
documentation "stm32_how_to_use_usb_cdc_for_validation") or a smaller --n for a first run.
Check the "I[1]: (N, ...)" line that `validate` prints: if board accuracy comes out near 11 %, the
layout is wrong; rebuild with the other --layout.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASSES, PatchDataset, eval_tf, list_folder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ext", required=True, help="CRC-VAL-HE-7K root")
ap.add_argument("--n", type=int, default=1000, help="number of patches (class-stratified); 0 = all 7180")
ap.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw")
ap.add_argument("--img", type=int, default=224)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="deploy/stm32_val.npz")
a = ap.parse_args()

df = list_folder(a.ext)
if a.n and a.n < len(df):
    # proportional stratification, so the subset keeps the 7K class mix
    df = df.groupby("label").sample(frac=a.n / len(df), random_state=a.seed).reset_index(drop=True)
ds = PatchDataset(df, eval_tf(a.img))
x = np.stack([ds[i][0].numpy() for i in range(len(ds))]).astype(np.float32)
if a.layout == "nhwc":
    x = x.transpose(0, 2, 3, 1).copy()
y = df.label.to_numpy()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, x_test=x, y_test=np.eye(len(CLASSES), dtype=np.float32)[y], labels=y,
         paths=df.path.to_numpy().astype(str))
print(f"wrote {a.out}: {x.shape} {x.dtype}, {x.nbytes / 1e6:.0f} MB, per class:",
      dict(zip(CLASSES, np.bincount(y, minlength=len(CLASSES)).tolist())))
