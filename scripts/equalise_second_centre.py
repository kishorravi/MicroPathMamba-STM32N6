"""Equalise colour and sharpness between the training patches and the second-centre tiles, then score again.

Plan: the addendum of docs/second_centre_plan.md. No retraining. The unmodified external tiles were scored by predict_second_centre.py. The targets come from training patches only (--ref), and the
settings of each external set from 1 800 of its tiles without their labels.

python scripts/equalise_second_centre.py --ref train_ref.npz --stanford <predictions/stanford> --tcga <predictions/tcga> \
    --crc7k CRC-VAL-HE-7K --out results/equalise --model micropathmamba=best.pt
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import MEAN, STD  # noqa: E402

STRICT = ["ADI", "LYM", "MUC", "MUS", "NOR", "TUM"]
M = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
WHITE = torch.tensor([0.950456, 1.0, 1.088754])


# --- colour, set level: CIELAB mean and SD ---------------------------------------------------------------------------
def rgb2lab(x):
    """x: (N, 3, H, W) sRGB in [0, 1]."""
    lin = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    t = torch.einsum("ij,njhw->nihw", M, lin) / WHITE.view(3, 1, 1)
    f = torch.where(t > 0.008856, t.clamp_min(1e-8) ** (1 / 3), 7.787 * t + 16 / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def lab2rgb(lab):
    fy = (lab[:, 0] + 16) / 116
    f = torch.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    t = torch.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * WHITE.view(3, 1, 1)
    lin = torch.einsum("ij,njhw->nihw", torch.linalg.inv(M), t).clamp(0, 1)
    return torch.where(lin > 0.0031308, 1.055 * lin.clamp_min(1e-8) ** (1 / 2.4) - 0.055, 12.92 * lin).clamp(0, 1)


def lab_stats(x):
    m, q = [], []
    for i in range(0, len(x), 100):
        lab = rgb2lab(to_t(x[i:i + 100]))
        m.append(lab.mean((2, 3)))
        q.append((lab ** 2).mean((2, 3)))
    m, q = torch.cat(m).mean(0), torch.cat(q).mean(0)
    return m, (q - m ** 2).sqrt()


def match_colour(x, src, dst):
    v = (3, 1, 1)
    return lab2rgb((rgb2lab(x) - src[0].view(v)) / src[1].view(v) * dst[1].view(v) + dst[0].view(v))


# --- colour, tile level: Macenko -------------------------------------------------------------------------------------
def stains(im, io=240, beta=0.15, alpha=1):
    """Stain vectors (3, 2), the 99th percentile of their concentrations, and the concentrations; None without tissue."""
    od = -np.log((im.reshape(-1, 3).astype(np.float64) + 1) / io)
    t = od[(od > beta).all(1)]
    if len(t) < 500:
        return None
    v = np.linalg.eigh(np.cov(t.T))[1][:, 1:]
    v = v * np.where(v[0] < 0, -1, 1)  # the sign of an eigenvector is arbitrary; optical densities are positive
    phi = np.arctan2(*(t @ v).T[::-1])
    a, b = (v @ np.array([np.cos(p), np.sin(p)]) for p in np.percentile(phi, [alpha, 100 - alpha]))
    he = np.array([a, b] if a[0] > b[0] else [b, a]).T
    c = np.linalg.pinv(he) @ od.T
    top = np.percentile(c, 99, axis=1)
    return (he, top, c) if (top > 1e-3).all() else None


def macenko(args):
    im, he_ref, top_ref = args
    s = stains(im)
    if s is None:  # too little tissue to estimate the stains: leave the tile as it is
        return im, False
    c = s[2] * (top_ref / s[1])[:, None]
    return np.clip(240 * np.exp(-he_ref @ c), 0, 255).T.reshape(im.shape).astype(np.uint8), True


# --- sharpness -------------------------------------------------------------------------------------------------------
def gauss(x, sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).expand(3, 1, -1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), "reflect"), k.unsqueeze(2), groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), "reflect"), k.unsqueeze(3), groups=3)


def set_sharpness(x, s):
    """s > 0: unsharp mask of that amount (sigma 1 px). s < 0: Gaussian blur with sigma -s."""
    if s == 0:
        return x
    return gauss(x, -s) if s < 0 else (x + s * (x - gauss(x, 1.0))).clamp(0, 1)


def sharpness(x):
    g = 255 * x.mean(1)
    d = 4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]
    return d.flatten(1).std(1).mean().item()


def fit_sharpness(x, target):
    """Bisection for the one setting that gives the set the target sharpness."""
    lo, hi = (0.0, 8.0) if sharpness(x) < target else (-3.0, -0.2)
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sharpness(set_sharpness(x, mid)) < target else (lo, mid)
    return (lo + hi) / 2


# ---------------------------------------------------------------------------------------------------------------------
def to_t(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2).float().div(255)


class Tiles:
    """uint8 tiles of a memory map, read batch by batch."""

    def __init__(self, data, idx, core=slice(None)):
        self.data, self.idx, self.core = data, idx, core

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return np.stack([self.data[j][self.core, self.core] for j in self.idx[i]])


def main():
    ap = argparse.ArgumentParser()
    for k in ["ref", "stanford", "tcga", "crc7k", "out"]:
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--model", action="append", default=[], help="registry name=checkpoint")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sets", nargs="+", default=["stanford_resize", "stanford_scale", "tcga_resize", "crc7k"])
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    
    # data: uint8 tiles of the six classes, core = the part that holds tissue (the training-scale view has a mirrored border)
    def external(folder, view):
        files = np.load(folder / "resize" / "micropathmamba.npz")["files"].astype(str)
        keep = np.flatnonzero(np.isin([f.split("/")[0] for f in files], STRICT))
        d = np.load(folder / f"tiles_{view}.npy", mmap_mode="r")
        core = slice(48, 176) if view == "scale" else slice(None)
        return Tiles(d, keep[::a.stride], core), files[keep][::a.stride]

    f7 = sorted(f for c in STRICT for f in (a.crc7k / {"NOR": "NORM"}.get(c, c)).glob("*.tif"))[::a.stride]
    data = {"stanford_resize": lambda: external(a.stanford, "resize"), "stanford_scale": lambda: external(a.stanford, "scale"),
            "tcga_resize": lambda: external(a.tcga, "resize"),
            "tcga_scale": lambda: external(a.tcga, "scale"),  # estimated pixel size, see estimate_tile_scale.py
            "crc7k": lambda: (np.stack([np.asarray(Image.open(f).convert("RGB")) for f in f7]),
                              np.array([f"{f.parent.name}/{f.name}" for f in f7]))}

    ref = np.load(a.ref)["x"]
    s = [q for q in map(stains, ref) if q is not None]
    he = np.median([q[0] for q in s], 0)
    he /= np.linalg.norm(he, axis=0)
    top = np.median([q[1] for q in s], 0)
    # sharpness: every third tile of a sample is enough for one number and saves memory
    target = {"lab": lab_stats(ref), "sharpness": sharpness(to_t(ref[::3]))}
    settings = {"reference": {"stains_HE": he.tolist(), "concentration_99": top.tolist(), "n_stain_patches": len(s),
                              "lab_mean": target["lab"][0].tolist(), "lab_sd": target["lab"][1].tolist(),
                              "sharpness": target["sharpness"]}}

    def sample(x):
        rng = np.random.default_rng(0)
        return x[np.sort(rng.choice(len(x), min(1800, len(x)), replace=False))]

    import onnxruntime as ort
    from models import build_model
    nets = {}
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = a.threads
    for spec in a.model:  # FP32 through ONNX Runtime: three times faster than PyTorch on a CPU, same outputs
        n, p = spec.split("=", 1)
        net = build_model(n, 9, pretrained=False)
        net.load_state_dict(torch.load(p, map_location="cpu"))
        g = a.out / f"{n}_{'_'.join(a.sets)}.onnx"
        torch.onnx.export(net.eval(), torch.zeros(2, 3, 224, 224), g, input_names=["input"], output_names=["y"], opset_version=17,
                          dynamic_axes={"input": {0: "n"}, "y": {0: "n"}}, dynamo=False)
        nets[n] = ort.InferenceSession(str(g), opt, providers=["CPUExecutionProvider"])
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)

    def save():
        name = "_".join(a.sets) if len(a.sets) < 4 else "all"
        (a.out / f"settings_{name}.json").write_text(json.dumps(settings, indent=1))

    def run(name, cond, x, names, fn):
        t, probs = time.time(), {n: [] for n in nets}
        files = {n: a.out / name / cond / f"{n}.npz" for n in nets}
        if all(f.exists() for f in files.values()):
            return
        with torch.inference_mode():
            for i in range(0, len(x), 32):
                b = (fn(to_t(x[i:i + 32])) * 255).round() / 255
                if b.shape[-1] == 128:
                    b = to_t(np.pad((b * 255).round().byte().permute(0, 2, 3, 1).numpy(), ((0, 0), (48, 48), (48, 48), (0, 0)), "symmetric"))
                b = (b - mean) / std
                for n, m in nets.items():
                    probs[n].append(torch.softmax(torch.from_numpy(m.run(None, {"input": b.numpy()})[0]), 1))
        for n, f in files.items():
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, probs=torch.cat(probs[n]).numpy(), labels=np.array([q.split("/")[0] for q in names]), files=names)
        print(f"{name}/{cond}: {len(x)} tiles, {time.time() - t:.0f} s", flush=True)

    def measure(x):
        q = sample(x)
        few = to_t(q[::3])
        return {"lab": lab_stats(q), "sharpness": sharpness(few)}, few

    seen = {}
    for name in ["stanford_resize", "stanford_scale", "tcga_resize", "tcga_scale"]:
        if name not in a.sets and ("crc7k" not in a.sets or name == "tcga_scale"):
            continue
        x, names = data[name]()
        src, q = measure(x)
        seen[name] = src
        if name not in a.sets:
            continue
        amount = fit_sharpness(q, target["sharpness"])
        both = fit_sharpness(match_colour(q, src["lab"], target["lab"]), target["sharpness"])
        few = [macenko((im, he, top))[0] for im in sample(x)[::3]]
        amount_m = fit_sharpness(to_t(np.stack(few)), target["sharpness"])
        skipped = []
        settings[name] = {"lab_mean": src["lab"][0].tolist(), "lab_sd": src["lab"][1].tolist(), "sharpness": src["sharpness"],
                          "sharpen": amount, "sharpen_after_colour": both, "sharpen_after_macenko": amount_m,
                          "macenko_skipped": 0}
        save()
        col = lambda b: match_colour(b, src["lab"], target["lab"])  # noqa: E731
        if name == "tcga_scale":
            run(name, "none", x, names, lambda b: b)
        run(name, "colour", x, names, col)

        # normalise once and keep the tiles for both conditions that use them
        cache = a.out / f"macenko_{name}_{a.stride}.npy"
        if not cache.exists():
            tmp = cache.with_suffix(".tmp.npy")
            with ProcessPoolExecutor() as pool:
                mem = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(x), *x[:1].shape[1:]))
                for i in range(0, len(x), 512):
                    res = list(pool.map(macenko, ((im, he, top) for im in x[i:i + 512]), chunksize=16))
                    mem[i:i + 512] = np.stack([o[0] for o in res])
                    skipped.append(sum(not o[1] for o in res))
            mem.flush()
            tmp.rename(cache)
            settings[name]["macenko_skipped"] = sum(skipped)
        xm = Tiles(np.load(cache, mmap_mode="r"), np.arange(len(x)))
        run(name, "macenko", xm, names, lambda b: b)
        run(name, "sharpness", x, names, lambda b: set_sharpness(b, amount))
        run(name, "colour_sharpness", x, names, lambda b: set_sharpness(col(b), both))
        run(name, "macenko_sharpness", xm, names, lambda b: set_sharpness(b, amount_m))
        save()

    if "crc7k" not in a.sets:
        return
    x, names = data["crc7k"]()
    src, q = measure(x)
    run("crc7k", "none", x, names, lambda b: b)
    for name in ["stanford_resize", "tcga_resize"]:
        dst = seen[name]
        col = lambda b: match_colour(b, src["lab"], dst["lab"])  # noqa: E731
        amount, both = fit_sharpness(q, dst["sharpness"]), fit_sharpness(col(q), dst["sharpness"])
        settings[f"crc7k_to_{name}"] = {"sharpen": amount, "sharpen_after_colour": both}
        run("crc7k", f"colour_{name}", x, names, col)
        run("crc7k", f"sharpness_{name}", x, names, lambda b: set_sharpness(b, amount))
        run("crc7k", f"both_{name}", x, names, lambda b: set_sharpness(col(b), both))
    save()


if __name__ == "__main__":
    main()
