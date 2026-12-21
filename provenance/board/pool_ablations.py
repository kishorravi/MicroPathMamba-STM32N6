"""Pool the ablation board sessions (ST Edge AI Model Bench, 2026-12-21).
Input: ablation_sessions.txt, one line per session:
  time;variant;flash_kb;ram_kb;n;duration-string;HW/SW string;cos;snr;l2r
Output: ablation_board_pooled.csv / .json. Pooled SD combines within- and between-session variance."""
import csv, json, math, re, sys
from collections import defaultdict
from pathlib import Path

D = Path(__file__).parent
src = D / (sys.argv[1] if len(sys.argv) > 1 else "ablation_sessions.txt")
LABEL = {"micropathmamba": "Anchor (2 blocks, N=16, 4 heads, bidirectional, decay)",
         "micropathmamba_b1": "1 SSM block", "micropathmamba_n4": "State size N=4",
         "micropathmamba_n8": "State size N=8", "micropathmamba_n32": "State size N=32",
         "micropathmamba_h2": "2 heads", "micropathmamba_h8": "8 heads",
         "micropathmamba_causal": "Causal (forward-only) scan", "micropathmamba_nodecay": "No decay term",
         "micropathmamba_attn": "Softmax attention mixer"}
g = defaultdict(list)
for line in src.read_text().splitlines():
    if not line.strip():
        continue
    t, v, fl, ram, n, dur, hw, cos, snr, l2r = line.split(";")
    mean, mn, mx, sd = map(float, re.match(r"([\d.]+) ms by sample \(([\d.]+)/([\d.]+)/([\d.]+)\)", dur).groups())
    npu, cpu, ctrl = map(float, re.findall(r"([\d.]+)%", hw))
    g[v].append(dict(time=t, n=int(n), mean=mean, min=mn, max=mx, sd=sd, npu=npu, cpu=cpu, ctrl=ctrl,
                     flash=float(fl), ram=float(ram), cos=float(cos), snr=float(snr), l2r=float(l2r)))
anchor = None
rows = []
for v in LABEL:
    s = g.get(v, [])
    if not s:
        continue
    N = sum(x["n"] for x in s)
    M = sum(x["mean"] * x["n"] for x in s) / N
    sd = math.sqrt(sum(x["n"] * (x["sd"] ** 2 + (x["mean"] - M) ** 2) for x in s) / N)
    if v == "micropathmamba":
        anchor = M
    rows.append(dict(variant=v, description=LABEL[v], sessions=len(s), n=N, mean_ms=round(M, 3), sd_ms=round(sd, 3),
                     min_ms=min(x["min"] for x in s), max_ms=max(x["max"] for x in s),
                     delta_vs_anchor_ms=None, flash_kb=s[0]["flash"], ram_kb=s[0]["ram"],
                     npu_pct=round(sum(x["npu"] for x in s) / len(s), 1), cpu_pct=round(sum(x["cpu"] for x in s) / len(s), 1),
                     ctrl_pct=round(sum(x["ctrl"] for x in s) / len(s), 1), cos=s[0]["cos"], snr_db=round(s[0]["snr"], 1),
                     outputs_identical_across_sessions=len({(x["cos"], x["l2r"]) for x in s}) == 1))
for r in rows:
    r["delta_vs_anchor_ms"] = round(r["mean_ms"] - anchor, 2)
(D / "ablation_board_pooled.json").write_text(json.dumps(rows, indent=1))
with (D / "ablation_board_pooled.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['variant']:24s} s={r['sessions']} n={r['n']:3d} {r['mean_ms']:7.3f} ± {r['sd_ms']:.3f} "
          f"[{r['min_ms']:.3f}, {r['max_ms']:.3f}] d={r['delta_vs_anchor_ms']:+.2f} flash={r['flash_kb']} ram={r['ram_kb']} "
          f"NPU/CPU/ctrl={r['npu_pct']}/{r['cpu_pct']}/{r['ctrl_pct']} cos={r['cos']} snr={r['snr_db']} same={r['outputs_identical_across_sessions']}")
