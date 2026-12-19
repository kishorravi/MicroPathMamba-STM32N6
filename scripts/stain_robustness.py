"""Test-time stain / acquisition robustness on CRC-VAL-HE-7K (no new data, no retraining).

Every model sees exactly the same perturbed images: each perturbation is seeded by
(condition, image index), so FP32 PyTorch, FP32 ONNX and INT8 ONNX runs are paired.

Conditions
  clean        unchanged
  hed_0.01/0.02/0.04   HED-space stain jitter (Tellez et al. 2018): per image and per channel,
                       s' = s * U(1-sigma, 1+sigma) + U(-sigma, sigma) in Ruifrok-Johnston HED space
  hsv          brightness/contrast/saturation 0.2, hue 0.05 (random per image)
  jpeg_q50 / jpeg_q30  JPEG re-compression
  blur_s1.0    Gaussian blur, sigma 1 px (focus variation)
  zoom_1.75    centre crop 128 px resized to 224 (1.75x magnification change)

Examples
  python scripts/stain_robustness.py --data CRC-VAL-HE-7K --out results/stain \
      --model micropathmamba=runs/micropathmamba/f0_s1/best.pt --model mobilenetv3_s=runs/mobilenetv3_s/f0_s1/best.pt
  python scripts/stain_robustness.py --data CRC-VAL-HE-7K --out results/stain \
      --onnx student_int8=deploy/student_int8.onnx
  python scripts/stain_robustness.py --summarise results/stain   # tables only
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CONDITIONS = ["clean", "hed_0.01", "hed_0.02", "hed_0.04", "hsv", "jpeg_q50", "jpeg_q30", "blur_s1.0", "zoom_1.75"]
IMG = 224


def list_images(root):
    paths, labels = [], []
    for ci, c in enumerate(CLASSES):
        fs = sorted(p for p in (Path(root) / c).iterdir() if p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"})
        paths += fs; labels += [ci] * len(fs)
    return paths, np.array(labels)


def _rng(cond, i):
    return np.random.default_rng([zlib.crc32(cond.encode()), i])


def hed_jitter(img: Image.Image, sigma, rng):
    from skimage.color import hed2rgb, rgb2hed
    x = np.asarray(img, np.float64) / 255.0
    hed = rgb2hed(x)
    a = rng.uniform(1 - sigma, 1 + sigma, 3); b = rng.uniform(-sigma, sigma, 3)
    rgb = np.clip(hed2rgb(hed * a + b), 0, 1)
    return Image.fromarray((rgb * 255 + 0.5).astype(np.uint8))


def perturb(img: Image.Image, cond: str, i: int) -> Image.Image:
    img = img.convert("RGB")
    if img.size != (IMG, IMG):
        img = img.resize((IMG, IMG), Image.BILINEAR)
    if cond == "clean":
        return img
    rng = _rng(cond, i)
    if cond.startswith("hed_"):
        return hed_jitter(img, float(cond.split("_")[1]), rng)
    if cond == "hsv":
        f = rng.uniform(0.8, 1.2, 3); h = rng.uniform(-0.05, 0.05)
        img = ImageEnhance.Brightness(img).enhance(f[0])
        img = ImageEnhance.Contrast(img).enhance(f[1])
        img = ImageEnhance.Color(img).enhance(f[2])
        hsv = np.asarray(img.convert("HSV")).copy()
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + int(round(h * 255))) % 256).astype(np.uint8)
        return Image.fromarray(hsv, "HSV").convert("RGB")
    if cond.startswith("jpeg_q"):
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(cond[6:])); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if cond.startswith("blur_s"):
        return img.filter(ImageFilter.GaussianBlur(float(cond[6:])))
    if cond.startswith("zoom_"):
        z = float(cond[5:]); c = int(round(IMG / z)); o = (IMG - c) // 2
        return img.crop((o, o, o + c, o + c)).resize((IMG, IMG), Image.BILINEAR)
    raise ValueError(cond)


def to_input(img: Image.Image) -> np.ndarray:
    x = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def build_batch_iter(paths, cond, bs, workers):
    """Yields float32 NCHW batches of perturbed images, in order."""
    from concurrent.futures import ThreadPoolExecutor
    def load(i):
        return to_input(perturb(Image.open(paths[i]), cond, i))
    with ThreadPoolExecutor(workers) as ex:
        for s in range(0, len(paths), bs):
            yield np.stack(list(ex.map(load, range(s, min(s + bs, len(paths))))))


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def run_torch(name, ckpt, paths, conds, out, bs, workers):
    import torch
    from models import build_model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch = name.split("@")[0]
    if arch.startswith("micropathmamba_kd-"):
        arch = "micropathmamba"
    m = build_model(arch, 9, pretrained=False)
    sd = torch.load(ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and not any(k.endswith(".weight") for k in list(sd)[:5]):
        sd = sd["model"]
    m.load_state_dict(sd); m.to(dev).eval()
    for cond in conds:
        f = out / name / f"{cond}.npz"
        if f.exists(): continue
        t0 = time.time(); P = []
        with torch.no_grad():
            for x in build_batch_iter(paths, cond, bs, workers):
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    z = m(torch.from_numpy(x).to(dev, non_blocking=True))
                P.append(torch.softmax(z.float(), 1).cpu().numpy())
        save(f, np.concatenate(P)); print(f"{name:34s} {cond:10s} {time.time()-t0:6.1f}s", flush=True)


def run_onnx(name, path, paths, conds, out, workers):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = workers
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]; static1 = inp.shape[0] == 1
    for cond in conds:
        f = out / name / f"{cond}.npz"
        if f.exists(): continue
        t0 = time.time(); P = []
        for x in build_batch_iter(paths, cond, 64, workers):
            if static1:
                P += [softmax(sess.run(None, {inp.name: xi[None]})[0]) for xi in x]
            else:
                P.append(softmax(sess.run(None, {inp.name: x})[0]))
        save(f, np.concatenate(P)); print(f"{name:34s} {cond:10s} {time.time()-t0:6.1f}s", flush=True)


def save(f, probs):
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, probs=probs.astype(np.float32))


# ---------------------------------------------------------------- summary
def metrics(P, y):
    p = P.argmax(1); n = len(y)
    cm = np.zeros((9, 9), int); np.add.at(cm, (y, p), 1)
    tp = np.diag(cm); f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    conf = P.max(1); bins = np.linspace(0, 1, 16); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (conf > lo) & (conf <= hi)
        if k.any(): ece += k.mean() * abs((p[k] == y[k]).mean() - conf[k].mean())
    sens = tp / cm.sum(1)
    return dict(acc=(p == y).mean(), macro_f1=f1.mean(), bal_acc=sens.mean(), ece=ece,
                MUS_sens=sens[5], STR_sens=sens[7], DEB_sens=sens[2])


def summarise(out: Path, labels):
    import csv
    rows = []
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        if not (d / "clean.npz").exists(): continue
        clean = np.load(d / "clean.npz")["probs"]; pc = clean.argmax(1)
        base = metrics(clean, labels)
        for cond in CONDITIONS:
            f = d / f"{cond}.npz"
            if not f.exists(): continue
            P = np.load(f)["probs"]; r = metrics(P, labels)
            r.update(model=d.name, condition=cond, d_macro_f1=r["macro_f1"] - base["macro_f1"],
                     d_acc=r["acc"] - base["acc"], flip_rate=(P.argmax(1) != pc).mean())
            rows.append(r)
    keys = ["model", "condition", "acc", "macro_f1", "d_acc", "d_macro_f1", "flip_rate", "bal_acc", "ece",
            "MUS_sens", "STR_sens", "DEB_sens"]
    with open(out / "stain_robustness_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader()
        for r in rows: w.writerow({k: (round(float(r[k]), 4) if k not in ("model", "condition") else r[k]) for k in keys})
    # wide table: macro-F1 drop (points) per condition, plus mean over the perturbed conditions
    models = sorted({r["model"] for r in rows})
    with open(out / "stain_robustness_dF1_wide.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["model", "clean_macro_f1"] + CONDITIONS[1:] + ["mean_drop", "worst_drop"])
        for m in models:
            rr = {r["condition"]: r for r in rows if r["model"] == m}
            d = [100 * rr[c]["d_macro_f1"] for c in CONDITIONS[1:] if c in rr]
            w.writerow([m, round(100 * rr["clean"]["macro_f1"], 2)] +
                       [round(100 * rr[c]["d_macro_f1"], 2) if c in rr else "" for c in CONDITIONS[1:]] +
                       [round(float(np.mean(d)), 2) if d else "", round(float(np.min(d)), 2) if d else ""])
    print((out / "stain_robustness_dF1_wide.csv").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", default=[], help="name=path/to/best.pt")
    ap.add_argument("--onnx", action="append", default=[], help="name=path/to/model.onnx")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N images per class")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.data:
        paths, labels = list_images(a.data)
        if a.limit:
            keep = np.concatenate([np.where(labels == c)[0][:a.limit] for c in range(9)])
            paths, labels = [paths[i] for i in keep], labels[keep]
        np.save(out / "labels.npy", labels)
        json.dump({"n": len(paths), "conditions": a.conditions, "files": [p.name for p in paths]}, open(out / "manifest.json", "w"))
        for spec in a.model:
            n, p = spec.split("=", 1); run_torch(n, p, paths, a.conditions, out, a.bs, a.workers)
        for spec in a.onnx:
            n, p = spec.split("=", 1); run_onnx(n, p, paths, a.conditions, out, a.workers)
    summarise(out, np.load(out / "labels.npy"))


if __name__ == "__main__":
    main()
