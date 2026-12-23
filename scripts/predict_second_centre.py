"""Predict STARC-9 style validation tiles (root/<CLASS>/*.png) with checkpoints or ONNX graphs.

python scripts/predict_second_centre.py --root STANFORD-CRC-HE-VAL-SMALL --view resize --out results/second_centre/stanford \
    --model micropathmamba=runs/micropathmamba/f0_s1/best.pt --onnx student_int8=models/onnx/student_int8.onnx
view resize: tile resized to 224 px. view scale: tile at 0.5 um/px (128 px), mirrored to 224 px.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import MEAN, STD  # noqa: E402


def load(args):
    path, view = args
    im = Image.open(path).convert("RGB")
    if view == "resize":
        return np.asarray(im.resize((224, 224), Image.BILINEAR))
    return np.pad(np.asarray(im.resize((128, 128), Image.BILINEAR)), ((48, 48), (48, 48), (0, 0)), "symmetric")


def tiles(root, view, cache):
    """Decoded tiles as a uint8 memory map, shared by all models."""
    files = sorted(Path(root).glob("*/*.png"))
    labels = np.array([f.parent.name for f in files])
    if not cache.exists():
        tmp = cache.with_suffix(".tmp.npy")
        a = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(files), 224, 224, 3))
        with ProcessPoolExecutor() as ex:
            for i, im in enumerate(ex.map(load, ((f, view) for f in files), chunksize=64)):
                a[i] = im
        a.flush()
        tmp.rename(cache)
    return np.load(cache, mmap_mode="r"), labels, np.array([f"{f.parent.name}/{f.name}" for f in files])


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--view", choices=["resize", "scale"], default="resize")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", default=[], help="name[@registry_name]=checkpoint")
    ap.add_argument("--onnx", action="append", default=[], help="name=graph.onnx")
    ap.add_argument("--no-ort-opt", action="store_true", help="disable ONNX Runtime graph optimisations")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th tile (smoke test)")
    ap.add_argument("--strict", action="store_true", help="only the six classes of the primary endpoint")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast on the CPU (large models)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data, labels, names = tiles(a.root, a.view, out / f"tiles_{a.view}.npy")
    idx = np.arange(0, len(labels), a.stride)
    if a.strict:
        idx = idx[np.isin(labels[idx], ["ADI", "LYM", "MUC", "MUS", "NOR", "TUM"])]
    if a.threads:
        torch.set_num_threads(a.threads)
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)

    def batches(bs):
        for i in range(0, len(idx), bs):
            x = torch.from_numpy(np.ascontiguousarray(data[idx[i:i + bs]])).permute(0, 3, 1, 2).float().div(255)
            yield x.sub(mean).div(std)

    def runner(kind, name, path):
        if kind == "onnx":
            import onnxruntime as ort
            o = ort.SessionOptions()
            o.intra_op_num_threads = a.threads
            if a.no_ort_opt:
                o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
            return 1, lambda x: torch.from_numpy(s.run(None, {"input": x.numpy()})[0])
        from models import build_model
        m = build_model(name.split("@")[-1], 9, pretrained=False)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m.to(dev).eval()
        if a.bf16:
            def fn(x):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    return m(x).float()
            return a.bs, fn
        return a.bs, lambda x: m(x.to(dev)).float().cpu()

    for kind, spec in [("pt", s) for s in a.model] + [("onnx", s) for s in a.onnx]:
        name, path = spec.split("=", 1)
        f = out / a.view / f"{name.split('@')[0]}.npz"
        if f.exists():
            continue
        bs, fn = runner(kind, name, path)
        t = time.time()
        with torch.inference_mode():
            p = torch.cat([torch.softmax(fn(x), 1) for x in batches(bs)]).numpy()
        f.parent.mkdir(exist_ok=True)
        np.savez_compressed(f, probs=p, labels=labels[idx], files=names[idx])
        print(f"{f}: {len(idx)} tiles, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
