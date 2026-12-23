"""Write the provenance record: which data, seed, environment, model file and script is behind each number.

python scripts/make_provenance.py --runs <runs dir>

Writes provenance/PROVENANCE.md, provenance/runs.csv and paper/tables/provenance.tex. The table below is
maintained by hand: edit it when a table or figure changes. Anything that was not recorded is written as a
gap; do not fill one in from memory.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "provenance"

SPLITS = {
    "D1": "Fold 0 of make_folds.py (stratified 3-fold, seed 123, patch level) on NCT-CRC-HE-100K for training and "
          "validation; all 7,180 CRC-VAL-HE-7K patches for testing",
    "D2": "As D1, but folds 0 to 2 of the same split are used as listed in interim/final_grid_results.md",
    "D3": "No image data: the compiled graph only",
}
ENVS = {
    "E1": "Training: Kaggle T4 (Swin-T and ResNet-50: Colab A100), Python 3.13 image. PyTorch and timm versions "
          "NOT LOGGED",
    "E2": "Host evaluation and quantization: PyTorch 2.16.0, timm 1.0.32, ONNX 1.24.0, ONNX Runtime 1.29.0",
    "E3": "ST Edge AI Core 4.0.1, stedgeai analyze",
    "E4": "ST Edge AI Core 4.1.0, Model Bench, STM32N6570-DK",
    "E5": "Multi-seed training with train_pack.py: Colab L4 (PyTorch 2.14.1+cu130, timm 1.0.32; env.json in "
          "interim/run_records/env_colab_l4.json; runs before commit ee5d7e4 wrote no env.json, see interim/run_records/README.md) "
          "and Kaggle T4 x2 (PyTorch 2.11.0+cu130, timm 1.0.30; interim/run_records/kaggle/*/env.json). INT8 of the "
          "ablations: Kaggle CPU, quantized with ablation_int8.sh, evaluated as in E7",
    "E6": "Environment NOT RECORDED",
    "E7": "INT8 cross-check: Kaggle CPU without VNNI, graph optimisations disabled; ONNX Runtime 1.29.0, ONNX 1.24.0, "
          "PyTorch 2.11.0+cpu, timm 1.0.32",
}
MODELS_NOTE = {
    "C": "PyTorch best.pt of each run; NOT RELEASED (kept by the authors)",
    "O": "ONNX files in models/ (hashes in models/SHA256SUMS)",
    "N": "No model file needed",
}
# status
OK = "Recomputed"      # scripts/check_numbers.py reproduces every checked cell
SRC = "Source file"    # the source file is in provenance/ or stm32/, but the values are not recomputed
GAP = "Gap"

# item, what it is, split, seed, env, model, script, source files, status, note
ROWS = [
    ("tab:repro", "Reproducibility settings", "D1", "1, 2", "E1, E2", "N", "train.py, make_folds.py", "", SRC,
     "Settings, not results"),
    ("tab:tierA", "Tier A accuracy", "D1", "1", "E1", "C", "train.py; check_numbers.py",
     "runs/<model>/metrics.json", OK, "Parameter and GMAC columns are not recomputed"),
    ("tab:perclass", "Per-class F1", "D1", "1", "E1", "C", "train.py; check_numbers.py",
     "runs/<model>/metrics.json", OK, ""),
    ("tab:calib", "Temperature scaling", "D1", "1", "E1", "C", "check_numbers.py", "val and test predictions", OK,
     "T is fitted on fold-0 validation"),
    ("tab:tierB", "STM32N6 compile analysis", "D3", "--", "E3", "N", "export_onnx.py, import_tierb.py",
     "stm32/tierB_analyze/*.csv", SRC, "Architecture-only weights; VMamba-T and MambaVision-T failures were "
     "entered by hand"),
    ("tab:tierC", "INT8 accuracy and footprint", "D1", "1", "E2, E3, E7", "O", "quantize_onnx.py, evaluate.py",
     "stm32/tierC_int8_host_2026-12-19.json, int8/float_qdq_check_2026-12-23.json", OK, "INT8 values confirmed in E7 "
     "within 0.2 points. FastViT-T8 FP32 is from the training run"),
    ("tab:fairq", "Best-practical INT8", "D1", "1", "E2, E7", "O", "quantize_onnx.py, evaluate.py",
     "int8/calibration_picks.json, int8/best_*.json, int8/float_qdq_check_2026-12-23.json", GAP, "The script that chose the calibration on 1,080 "
     "validation patches is not in the repository"),
    ("tab:tierB_board", "Student on the board", "D3", "1", "E4", "O",
     "stm32/board_repeated/pool_sessions.py", "stm32/board_repeated/*.json", SRC, ""),
    ("tab:board", "On-board latency and memory", "D3", "1", "E4", "O", "stm32/board_repeated/",
     "board/baselines_trained_pooled_2026-12-20.csv", OK, "Latency, flash and RAM checked against the session "
     "files. Arch-only column is not rechecked"),
    ("tab:stain", "Stain-variation check", "D1", "1", "E6", "C", "stain_robustness.py, stain_tables.py",
     "stain/*.csv", SRC, "Per-image predictions are not in the repository; library versions not recorded"),
    ("tab:extperclass", "Sensitivity and specificity per class", "D1", "1", "E1", "C",
     "stain_tables.py; check_numbers.py", "test predictions", OK, ""),
    ("tab:interim", "Multi-fold and multi-seed runs, mixer ablations", "D2", "1, 2, 3", "E5", "C", "train_pack.py; ablation_int8.sh; build_interim_table.py",
     "interim/final_grid_results.md; interim/run_records/", OK, "Recomputed by check_numbers.py from the per-run accuracies in "
     "final_grid_results.md, which interim/run_records/ ties to the run metrics. train_pack.py and ablation_int8.sh are in PR 13 of the code repository. Latency column: board sessions (E4)"),
    ("tab:selective", "Selective prediction", "D1", "1", "E1", "C", "check_numbers.py", "test predictions", OK, ""),
    ("supp. tables", "Full metrics, calibration, paired tests, student per class", "D1", "1", "E1", "C",
     "make_figures.py; check_numbers.py", "test predictions", OK, "Bootstrap intervals are not recomputed"),
    ("supp. INT8", "INT8 agreement table", "D1", "1", "E2", "O", "make_figures.py", "int8/*.json", GAP,
     "FastViT-T8: no agreement value, because its "
     "saved predictions (93.13 FP32, 89.30 INT8) do not match the released model"),
    ("supp. complexity", "Parameters, GMACs, ONNX nodes", "D3", "--", "E6", "N",
     "complexity.py, model_figures.py", "", GAP, "The CSV behind the table was not kept; rerun the scripts"),
    ("Data figures", "Figures drawn from predictions and histories", "D1", "1", "E1", "C", "make_figures.py",
     "runs/<model>/history.csv and predictions", SRC, "complexity.csv and the merged board JSON used as inputs "
     "were not kept"),
    ("Model figures", "Architecture, equivalence, operator figures", "D3", "--", "E6", "N",
     "arch_diagram.py, model_figures.py", "", SRC, "Labels of the parameters-vs-GMACs plot were redrawn with a "
     "temporary script"),
    ("Screenshots", "Model Bench and Colab screenshots", "D3", "--", "E4", "N", "manual captures", "", SRC, ""),
    ("Numbers in prose", "Text, abstract, highlights", "D1", "1", "E1, E2, E4", "C", "--", "", GAP,
     "Not checked automatically"),
]
GENERAL_GAPS = [
    "folds.csv is not tracked. It can be regenerated with make_folds.py --seed 123 from the same dataset files, "
    "but that has not been compared with the file used.",
    "The git commit of train.py behind each run was not recorded.",
    "PyTorch checkpoints are not released.",
    "Prediction files are not in the repository; runs.csv gives their SHA-256.",
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"


def tex(s):
    for a, b in (("_", r"\_"), ("*", r"$*$"), ("<", r"$<$"), (">", r"$>$")):
        s = s.replace(a, b)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()

    with open(OUT / "runs.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["model", "fold", "train_seed", "split_seed", "environment", "epochs_in_history",
                    "checkpoint", "ext_preds_sha256", "val_preds_sha256"])
        for d in sorted(Path(a.runs).iterdir()):
            f = d / "f0_s1"
            args = json.loads((f / "metrics.json").read_text())["args"]
            assert (args["fold"], args["seed"]) == (0, 1), d.name
            n = sum(1 for _ in open(f / "history.csv")) - 1
            w.writerow([d.name, args["fold"], args["seed"], 123, "E1", n, "not released",
                        sha(f / "ext_preds.npz"), sha(f / "val_preds.npz")])

    md = ["# Provenance of the numbers in the manuscript", "",
          "Written by `scripts/make_provenance.py`. Keys are the LaTeX labels in `paper/manuscript.tex`. "
          "Scripts are in `scripts/` unless a path is given; source files are in `provenance/` unless a path "
          "starts with `stm32/`.", ""]
    for title, d in (("Data splits", SPLITS), ("Environments", ENVS), ("Model files", MODELS_NOTE)):
        md += [f"## {title}", ""] + [f"- **{k}**: {v}." for k, v in d.items()] + [""]
    md += ["## Status", "",
           f"- **{OK}**: `scripts/check_numbers.py` reproduces the checked cells (see `check_report.md`).",
           f"- **{SRC}**: the source is identified but the values are not recomputed.",
           f"- **{GAP}**: something needed to trace or reproduce a value is missing.", "",
           "| Item | Content | Split | Seed | Env. | Model | Script | Source | Status | Note |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    md += ["| " + " | ".join(x or "--" for x in r) + " |" for r in ROWS]
    md += ["", "## Gaps that apply to every trained result", ""] + [f"- {g}" for g in GENERAL_GAPS]
    (OUT / "PROVENANCE.md").write_text("\n".join(md) + "\n")

    t = [r"\setlength{\tabcolsep}{3pt}",
         r"\begin{longtable}{@{}p{0.23\linewidth}p{0.04\linewidth}p{0.08\linewidth}p{0.08\linewidth}"
         r"p{0.03\linewidth}p{0.30\linewidth}p{0.13\linewidth}@{}}",
         r"\caption{Provenance of the reported numbers. D: data split; E: environment; M: model files "
         r"(codes below). Status \emph{Recomputed}: a script reproduces the checked cells from saved outputs; "
         r"\emph{Source file}: the source is identified but not recomputed; \emph{Gap}: something needed is "
         r"missing.}\label{tab:provenance}\\",
         r"\toprule", r"Item & D & Seed & E & M & Script & Status \\", r"\midrule", r"\endfirsthead",
         r"\toprule", r"Item & D & Seed & E & M & Script & Status \\", r"\midrule", r"\endhead"]
    notes = []
    for item, what, split, seed, env, model, script, _, status, note in ROWS:
        name = r"Table~\ref{%s}" % item if item.startswith("tab:") else item
        if status == GAP:
            notes.append((name, note))
        scr = r", \newline ".join(x if x in ("--", "manual captures") else r"\path{%s}" % x
                                   for x in script.replace(";", ",").split(", "))
        t.append(f"\\raggedright {name}: {tex(what)} & {split} & {seed} & {env} & {model} & {{\\raggedright {scr}\\par}} & "
                 f"{status} \\\\")
    t += [r"\bottomrule", r"\end{longtable}", r"\noindent\textbf{Codes.}"]
    t += [r"\begin{description}\setlength{\itemsep}{0pt}"]
    t += [f"\\item[{k}] {tex(v)}." for d in (SPLITS, ENVS, MODELS_NOTE) for k, v in d.items()]
    t += [r"\end{description}", r"\noindent\textbf{Gaps.}", r"\begin{itemize}\setlength{\itemsep}{0pt}"]
    t += [f"\\item {n}: {tex(x)}." for n, x in notes] + [f"\\item {tex(g)}" for g in GENERAL_GAPS]
    t += [r"\end{itemize}"]
    (ROOT / "paper/tables/provenance.tex").write_text("\n".join(t) + "\n")
    print(f"{len(ROWS)} items, {sum(r[8] == GAP for r in ROWS)} with gaps")


if __name__ == "__main__":
    main()
