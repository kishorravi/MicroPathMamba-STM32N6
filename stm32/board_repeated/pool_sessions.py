"""Pool repeated ST Model Bench validate sessions (n=30 each) into per-config latency stats.

Input: sessions.json, a list of {when, model, n, dur, hw, metrics, cycles} scraped from the run logs.
Each session reports mean (min/max/SD) over its n inferences; pooled SD combines within- and
between-session variance (equal n). Percentiles cannot be computed: per-inference times are not exported.
"""
import json, math, re, sys
from collections import defaultdict
from pathlib import Path

D = Path(__file__).parent
S = json.loads((D / "sessions.json").read_text())
NAMES = {"mpm_nokd_trained_int8_fp32decay.onnx": "MicroPathMamba, FP32 decay (no-KD weights)",
         "mpm_trained_int8_int8decay.onnx": "MicroPathMamba, all-INT8 decay (KD weights)",
         "mpm_cnn_trained_int8.onnx": "MicroPathMamba-CNN, no SSM"}
g = defaultdict(list)
for s in S:
    m = re.match(r"([\d.]+) ms by sample \(([\d.]+)/([\d.]+)/([\d.]+)\)", s["dur"])
    mean, mn, mx, sd = map(float, m.groups())
    hw = re.findall(r"([\d.]+)%", s["hw"])
    met = dict(re.findall(r"(\w+)=([-\d.na]+)", s["metrics"]))
    g[s["model"]].append(dict(n=int(s["n"]), mean=mean, min=mn, max=mx, sd=sd, hw=float(hw[0]),
                              sw=float(hw[1]), ctrl=float(hw[2]), cos=float(met["cos"]),
                              snr=float(met["snr"]), l2r=float(met["l2r"]), rmse=float(met["rmse"])))
rows = []
for k, v in g.items():
    N = sum(x["n"] for x in v)
    M = sum(x["mean"] * x["n"] for x in v) / N
    var = sum(x["n"] * (x["sd"] ** 2 + (x["mean"] - M) ** 2) for x in v) / N
    rows.append(dict(config=NAMES.get(k, k), onnx=k, sessions=len(v), n_total=N, mean_ms=round(M, 3),
                     pooled_sd_ms=round(math.sqrt(var), 3), min_ms=min(x["min"] for x in v),
                     max_ms=max(x["max"] for x in v),
                     session_means=[x["mean"] for x in v], npu_pct=v[0]["hw"], cpu_pct=v[0]["sw"],
                     ctrl_pct=v[0]["ctrl"], cos=v[0]["cos"], snr_db=v[0]["snr"], l2r=v[0]["l2r"]))
order = list(NAMES)
rows.sort(key=lambda r: order.index(r["onnx"]) if r["onnx"] in order else 9)
(D / "pooled_latency.json").write_text(json.dumps(rows, indent=1))
for r in rows:
    print(f"{r['config']:45s} sessions={r['sessions']} n={r['n_total']} mean={r['mean_ms']:.3f} "
          f"sd={r['pooled_sd_ms']:.3f} min={r['min_ms']:.3f} max={r['max_ms']:.3f} "
          f"NPU/CPU/ctrl={r['npu_pct']}/{r['cpu_pct']}/{r['ctrl_pct']} cos={r['cos']} snr={r['snr_db']}")
