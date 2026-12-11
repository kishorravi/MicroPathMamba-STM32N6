"""SYNTHETIC demo outputs for testing the figure/stats pipeline before any real run exists.

Writes runs_demo/ and results_demo/ with the same layout train.py, evaluate.py, complexity.py and
the STM32 template produce, filled with random-but-plausible predictions. NOTHING here is a result:
every figure made from it is stamped "SYNTHETIC DEMO" (make_figures.py --demo). Never cite it.

python scripts/make_demo_runs.py && python scripts/make_figures.py --demo
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
EXT_COUNTS = [1338, 847, 339, 634, 1035, 592, 741, 421, 1233]        # CRC-VAL-HE-7K class sizes
PARTNER = {0: 1, 1: 0, 2: 3, 3: 2, 4: 7, 5: 7, 6: 8, 7: 5, 8: 6}     # typical confusions
HARD = np.array([.2, .1, 1.2, .5, .8, 1.0, .9, 1.4, .7])             # per-class difficulty (ext)

# model -> (strength on external set, params M, GMACs, gpu ms) ; numbers are invented
MODELS = {
    "mambavision_t": (5.2, 31.8, 4.4, 6.1), "mambavision_t2": (5.0, 35.1, 5.1, 6.8),
    "mambavision_s": (5.3, 50.1, 7.5, 8.0), "vmamba_t": (5.1, 30.2, 4.9, 9.5),
    "convnextv2_t": (5.0, 27.9, 4.5, 4.2), "swin_t": (4.7, 27.5, 4.5, 5.0),
    "efficientvit_b1": (4.6, 7.5, 0.5, 3.1), "resnet50": (4.5, 23.5, 4.1, 3.0),
    "mobilenetv4_m": (4.6, 8.4, 1.0, 2.4), "mobilenetv3_s": (4.1, 0.94, 0.06, 1.9),
    "mobilenetv4_s": (4.2, 2.5, 0.19, 1.8), "mobileone_s0": (4.3, 4.3, 0.28, 1.6),
    "efficientnet_lite0": (4.3, 3.4, 0.39, 2.0), "repvit_m0_9": (4.5, 4.7, 0.82, 2.6),
    "fastvit_t8": (4.5, 3.3, 0.7, 3.3),
    "micropathmamba": (4.6, 2.35, 0.36, 2.2), "micropathmamba_cnn": (4.3, 2.29, 0.33, 1.7),
    "micropathmamba_tiny": (3.9, 0.95, 0.18, 1.9), "micropathmamba_kd-mambavision_t": (4.95, 2.35, 0.36, 2.2),
}


def make_logits(rng, labels, strength, shared, T=1.0):
    n = len(labels)
    z = rng.normal(0, 1.0, (n, 9)) * 0.9 + shared
    z[np.arange(n), labels] += strength - HARD[labels] * 1.6
    z[np.arange(n), [PARTNER[y] for y in labels]] += 1.3
    return z / T


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def metrics(p, y):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import all_metrics
    return all_metrics(p, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_demo")
    ap.add_argument("--results", default="results_demo")
    ap.add_argument("--n-val", type=int, default=3000)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    y_ext = np.repeat(np.arange(9), EXT_COUNTS)
    shared_ext = rng.normal(0, 1.1, (len(y_ext), 9))
    y_val = rng.integers(0, 9, a.n_val)
    shared_val = rng.normal(0, 0.6, (a.n_val, 9))
    seeds_for = lambda m: [1, 2, 3] if m in ("mambavision_t", "micropathmamba_kd-mambavision_t", "mobilenetv3_s",
                                             "convnextv2_t", "micropathmamba", "micropathmamba_cnn") else [1]
    for m, (s, *_r) in MODELS.items():
        for f in range(3):
            for sd in seeds_for(m):
                out = Path(a.runs) / m / f"f{f}_s{sd}"; out.mkdir(parents=True, exist_ok=True)
                r = np.random.default_rng(zlib.crc32(f"{m}{f}{sd}".encode()))
                t = 1.6 if "mamba" in m and "micro" not in m else (0.8 if "kd" in m else 1.0)   # calibration differs
                pe = softmax(make_logits(r, y_ext, s + r.normal(0, .08), shared_ext, T=1 / t))
                pv = softmax(make_logits(r, y_val, s + 2.2 + r.normal(0, .05), shared_val, T=1 / t))
                np.savez_compressed(out / "ext_preds.npz", probs=pe.astype(np.float32), labels=y_ext)
                np.savez_compressed(out / "val_preds.npz", probs=pv.astype(np.float32), labels=y_val)
                ep = np.arange(1, 31)
                va = 0.99 - 0.25 * np.exp(-ep / (4 + s / 2)) + r.normal(0, .003, 30) - (5.5 - s) * .004
                hist = pd.DataFrame(dict(epoch=ep, train_loss=0.5 + 1.6 * np.exp(-ep / 5) + r.normal(0, .01, 30),
                                         val_loss=0.05 + 0.9 * np.exp(-ep / 5) + .002 * ep + r.normal(0, .01, 30),
                                         val_acc=va, sec=r.normal(300, 10, 30)))
                hist.to_csv(out / "history.csv", index=False)
                json.dump({"args": {"model": m, "fold": f, "seed": sd, "demo": True},
                           "internal_cv": metrics(pv, y_val), "external_7k": metrics(pe, y_ext)},
                          open(out / "metrics.json", "w"))
        print("demo", m)

    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(model=m, params_M=p, gmacs_fvcore=g, int8_weights_MB=p, fp32_weights_MB=p * 4,
                       gpu_ms_bs1=ms, gpu_img_per_s_bs64=round(64000 / (ms * 9), 1), cpu1t_ms_bs1=ms * 40)
                  for m, (_, p, g, ms) in MODELS.items() if "_kd-" not in m]).to_csv(res / "complexity.csv", index=False)

    # INT8 host predictions for the deployed models (perturbed FP32 f0_s1 predictions)
    st = json.loads((Path(__file__).resolve().parents[1] / "results_template/stm32_measurements.json").read_text())
    st["st_edge_ai_version"] = "DEMO"; st["npu_mhz"] = 1000
    src = {"micropathmamba_int8": "micropathmamba_kd-mambavision_t", "micropathmamba_decayfp": "micropathmamba_kd-mambavision_t",
           "micropathmamba_cnn": "micropathmamba_cnn", "mobilenetv3_s": "mobilenetv3_s", "mobilenetv4_s": "mobilenetv4_s",
           "mobileone_s0": "mobileone_s0", "efficientnet_lite0": "efficientnet_lite0", "repvit_m0_9": "repvit_m0_9",
           "fastvit_t8": "fastvit_t8"}
    lat = dict(micropathmamba_int8=14.8, micropathmamba_decayfp=19.5, micropathmamba_cnn=9.6, mobilenetv3_s=4.1,
               mobilenetv4_s=6.3, mobileone_s0=7.9, efficientnet_lite0=9.0, repvit_m0_9=15.2, fastvit_t8=21.0)
    for key, m in src.items():
        d = np.load(Path(a.runs) / m / "f0_s1/ext_preds.npz")
        p = d["probs"]; noise = 0.10 if key != "micropathmamba_decayfp" else 0.04
        if key == "fastvit_t8":
            noise = 0.25
        pi = softmax(np.log(p + 1e-9) + rng.normal(0, noise * 4, p.shape))
        folder = {"micropathmamba_int8": "student_int8", "micropathmamba_decayfp": "student_int8_decayfp"}.get(key, f"{key}_int8")
        o = res / folder; o.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(o / "preds.npz", probs=pi.astype(np.float32), labels=d["labels"])
        mt = metrics(pi, d["labels"]); json.dump(mt, open(o / "metrics.json", "w"))
        e = st["on_device"][key]
        e.update(fp32_acc=float((p.argmax(1) == d["labels"]).mean()), int8_acc=mt["accuracy"],
                 int8_metrics=str(o / "metrics.json"), latency_ms=lat[key], latency_sd_ms=lat[key] * .02,
                 energy_mj=lat[key] * 0.22, ram_mb=round(0.8 + lat[key] / 12, 2), agreement_pct=99.0 + rng.random())
    for m, e in st["deployability"].items():
        big = m in ("vmamba_t", "mambavision_t")
        p = MODELS[m][1]
        e.update(status="OOM (ext. flash)" if big else "OK", weights_mb=round(p * 1.02, 2),
                 activations_mb=round(9.5 if big else 0.6 + p / 6, 2),
                 npu_epochs_pct=round(35 if big else (82 if m == "fastvit_t8" else 96 + rng.random() * 3), 1),
                 fallback_ops="Loop, CumSum, Einsum" if big else ("Softmax" if m == "fastvit_t8" else "none"))
    json.dump(st, open(res / "stm32_measurements.json", "w"), indent=1)
    print("wrote", a.runs, a.results, "(SYNTHETIC)")


if __name__ == "__main__":
    main()
