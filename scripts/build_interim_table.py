"""Build provenance/interim/final_grid_results.md and paper/tables/interim_seeds.tex (tab:interim) from the
per-run records in provenance/interim/run_records/ (see its README.md).
usage: python scripts/build_interim_table.py"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "provenance/interim/run_records"
colab = json.loads((REC / "colab_metrics_compact.json").read_text()); colab.pop("_keys")
R = {k: v[1][0] for k, v in colab.items()}                       # external_7k accuracy (Colab L4 and A100 runs)
for line in (REC / "kaggle_run_lines.jsonl").read_text().splitlines():  # seed-3 runs (Kaggle T4)
    j = json.loads(line); R[j["run"]] = j["external_7k"]["accuracy"]
for p in (REC / "kaggle").glob("*/metrics.json"):                 # full metrics.json, must agree with the lines
    m, cell = p.parent.name.rsplit("_f", 1); k = f"{m}/f{cell}"
    assert abs(json.loads(p.read_text())["external_7k"]["accuracy"] - R[k]) < 1e-12, k
acc = {k: round(100 * v, 3) for k, v in R.items()}  # the source file lists 3 decimals; stats use the same values
INT8 = json.loads((REC / "int8_f0_s3.json").read_text())
A = [("micropathmamba", r"\textbf{MicroPathMamba (student)}", "MicroPathMamba (student)", "29.07$^{a}$"),
     ("micropathmamba_cnn", "MicroPathMamba-CNN (no SSM blocks)", "MicroPathMamba-CNN", "17.07$^{a}$"),
     ("efficientnet_lite0", "EfficientNet-Lite0", "EfficientNet-Lite0", "22.85$^{a}$"),
     ("mobilenetv4_s", "MobileNetV4-Conv-S", "MobileNetV4-Conv-S", "10.78$^{a}$"),
     ("repvit_m0_9", "RepViT-M0.9", "RepViT-M0.9", "29.93$^{a}$")]
B = [("micropathmamba", r"\textbf{Student (2 blocks, $N=16$, 4 heads, bidir.)}", "Student", 2.349, 306.2, "29.07$^{a}$"),
     ("micropathmamba_cnn", "No SSM blocks (CNN)", "No SSM blocks", 1.918, 284.4, "17.07$^{a}$"),
     ("micropathmamba_b1", "One SSM block", "One SSM block", 2.134, 295.3, "22.98"),
     ("micropathmamba_n4", "State size $N=4$", "N=4", 2.341, 305.8, "28.93"),
     ("micropathmamba_n8", "State size $N=8$", "N=8", 2.344, 305.9, "28.89"),
     ("micropathmamba_n32", "State size $N=32$", "N=32", 2.359, 306.8, "29.29"),
     ("micropathmamba_h2", "2 heads", "2 heads", 2.348, 306.2, "24.35"),
     ("micropathmamba_h8", "8 heads", "8 heads", 2.350, 306.3, "37.23"),
     ("micropathmamba_causal", "Causal (forward-only) scan", "Causal scan", 2.349, 306.2, "29.32"),
     ("micropathmamba_nodecay", "No decay mask (decay $=1$)", "No decay mask", 2.349, 306.2, "20.52"),
     ("micropathmamba_attn", "Softmax attention in the mixer slot", "Softmax attention", 2.379, 307.9, "20.77")]
CELLS = [f"f{f}_s{s}" for f in range(3) for s in (1, 2, 3)]
F0 = ["f0_s1", "f0_s2", "f0_s3"]
f2 = lambda v: f"{v:.2f}"
f3 = lambda v: f"{v:.3f}"
def stats(m, cells):
    v = np.array([acc[f"{m}/{c}"] for c in cells]); ref = np.array([acc[f"micropathmamba/{c}"] for c in cells])
    return v, v.mean(), v.std(ddof=1), (v - ref).mean()
# ---- source file -----------------------------------------------------------------
md = ["# Final multi-fold / multi-seed results, held-out CRC-VAL-HE-7K accuracy (%)", "",
      "Source: `external_7k.accuracy` of each run's metrics.json (records under `run_records/`, see `run_records/README.md`); written by `scripts/build_interim_table.py`.",
      "Packed trainer (train_pack.py), FP32. Three folds x three seeds for pack A; fold 0 x three seeds for every variant.", "",
      "## Three folds x three seeds", "", "| Model | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
for m, _, name, _ in A:
    md.append(f"| {name} | " + " | ".join(f3(acc[f'{m}/{c}']) for c in CELLS) + " |")
md += ["", "## Fold 0, seeds 1-3", "", "| Model / variant | Seed 1 | Seed 2 | Seed 3 |", "|---|---|---|---|"]
for m, _, name, *_ in B:
    md.append(f"| {name} | " + " | ".join(f3(acc[f'{m}/{c}']) for c in F0) + " |")
md += ["", "Values are external_7k.accuracy x 100 rounded to 3 decimals; the paper's means, sample SDs and paired differences are computed from these values.", ""]
if INT8:
    md += ["## INT8, fold 0 seed 3", "", "| Variant | Decay in float | All INT8 (NPU decay) |", "|---|---|---|"]
    for m, _, name, *_ in B:
        d = INT8.get(f"{m}_decayfp"); n = INT8.get(f"{m}_npudecay")
        md.append(f"| {name} | {'--' if d is None else f3(100*d)} | {'--' if n is None else f3(100*n)} |")
    md.append("")
(ROOT / "provenance/interim/final_grid_results.md").write_text("\n".join(md) + "\n")
# ---- table -----------------------------------------------------------------------
t = [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrcrrrr}", r"\toprule",
     r"\multicolumn{9}{l}{\emph{(a) Three folds $\times$ three seeds (9 runs per model)}} \\",
     r"Model & & & Fold 0 & Fold 1 & Fold 2 & Mean $\pm$ SD & $\Delta$ vs.\ student & Board (ms) \\", r"\midrule"]
for m, tex, _, board in A:
    v, mu, sd, d = stats(m, CELLS)
    folds = [v[3*i:3*i+3].mean() for i in range(3)]
    t.append(f"{tex} & & & {f2(folds[0])} & {f2(folds[1])} & {f2(folds[2])} & {f2(mu)} $\\pm$ {f2(sd)} & "
             f"{'--' if m == 'micropathmamba' else ('+' if d >= 0 else '$-$') + f2(abs(d))} & {board} \\\\")
t += [r"\midrule", r"\multicolumn{9}{l}{\emph{(b) SSD-mixer ablations, fold~0, seeds 1--3 (3 runs per variant)}} \\",
      r"Variant & Params (M) & MMACs & INT8 dec.\ FP & INT8 all & Seeds 1/2/3 & Mean $\pm$ SD & $\Delta$ vs.\ student & Board (ms) \\",
      r"\midrule"]
for m, tex, _, p, macs, board in B:
    v, mu, sd, d = stats(m, F0)
    i8 = lambda k: "--" if INT8.get(f"{m}_{k}") is None else f2(round(100 * INT8[f"{m}_{k}"], 3))
    npu = "n/a" if m in ("micropathmamba_cnn", "micropathmamba_nodecay", "micropathmamba_attn") else i8("npudecay")
    t.append(f"{tex} & {p:.3f} & {macs:.1f} & {i8('decayfp')} & {npu} & {'/'.join(f2(x) for x in v)} & {f2(mu)} $\\pm$ {f2(sd)} & "
             f"{'--' if m == 'micropathmamba' else ('+' if d >= 0 else '$-$') + f2(abs(d))} & {board} \\\\")
    if m == "micropathmamba": t.append(r"\midrule")
t += [r"\bottomrule", r"\end{tabular}}"]
(ROOT / "paper/tables/interim_seeds.tex").write_text("\n".join(t) + "\n")
# summary for the prose
for m, *_ in A:
    v, mu, sd, d = stats(m, CELLS); print(f"A {m:22s} {mu:.2f} ± {sd:.2f}  d {d:+.2f}  folds " + " ".join(f2(v[3*i:3*i+3].mean()) for i in range(3)) + f"  min {v.min():.2f} max {v.max():.2f}")
for m, *_ in B:
    v, mu, sd, d = stats(m, F0); print(f"B {m:24s} {mu:.2f} ± {sd:.2f}  d {d:+.2f}")
