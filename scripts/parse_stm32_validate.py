"""
Turn one on-board `stedgeai validate --mode target` run into the numbers the paper reports.

Inputs
  --log    the console output of validate (redirect it: stedgeai validate ... | tee validate.log)
  --valio  <output dir>/network_val_io.npz written by validate (c_* = board, m_* = host reference)
  --valset the npz given to validate with -vi (scripts/make_stm32_valset.py), for the true labels
Outputs (JSON, merged into results/stm32_measurements.json under on_device/<--name> if --merge is given)
  latency_ms / latency_min_ms / latency_max_ms / latency_sd_ms   ("duration ... ms by sample (min/max/std)")
  cpu_cycles, cycles_per_macc, st_edge_ai_version, n_samples
  board_acc, board_f1_macro, board_mcc       board INT8 predictions vs ground truth
  host_ref_acc                                host reference model (the same INT8 ONNX) vs ground truth
  agreement_pct                               top-1 agreement board vs host reference

python scripts/parse_stm32_validate.py --log validate.log --valio st_ai_output/network_val_io.npz \
    --valset deploy/stm32_val_1000.npz --name micropathmamba_int8 --merge results/stm32_measurements.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn import metrics as skm


def first(pattern, text, cast=float, group=1):
    m = re.search(pattern, text, re.M)
    return cast(m.group(group).replace(",", "")) if m else None


def pick(npz, prefix):
    keys = sorted(k for k in npz.files if k.startswith(prefix))
    return npz[keys[0]] if keys else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--valio", required=True)
    ap.add_argument("--valset", required=True)
    ap.add_argument("--name", default="micropathmamba_int8")
    ap.add_argument("--out", default=None, help="write the parsed numbers to this JSON")
    ap.add_argument("--merge", default=None, help="also merge them into this stm32_measurements.json")
    a = ap.parse_args()

    log = Path(a.log).read_text(errors="ignore")
    r = {}
    # "duration : 28.016 ms by sample (28.010/28.023/0.004)"  (min/max/std)
    m = re.search(r"^\s*duration\s*:\s*([\d.]+)\s*ms by sample\s*\(([\d.]+)/([\d.]+)/([\d.]+)\)", log, re.M)
    if m:
        r.update(latency_ms=float(m.group(1)), latency_min_ms=float(m.group(2)),
                 latency_max_ms=float(m.group(3)), latency_sd_ms=float(m.group(4)))
    r["device_duration_ms"] = first(r"DEVICE duration\s*:\s*([\d.]+)\s*ms", log)
    r["n_samples"] = first(r"nb sample\(s\)\s*:\s*(\d+)", log, int)
    r["cpu_cycles"] = first(r"CPU cycles\s*:\s*\[\s*([\d,]+)", log, int)
    r["cycles_per_macc"] = first(r"cycles/MACC\s*:\s*([\d.]+)", log)
    r["st_edge_ai_version"] = first(r"(ST Edge AI Core v[\w.\-]+)", log, str)
    r["device"] = first(r"device\.desc\s*:\s*(.+)$", log, str)

    io = np.load(a.valio, allow_pickle=False)
    board, host = pick(io, "c_outputs"), pick(io, "m_outputs")
    vs = np.load(a.valset, allow_pickle=False)
    y = vs["labels"] if "labels" in vs.files else vs["y_test"].argmax(1)
    if board is not None:
        pb = board.reshape(len(board), -1).argmax(1)
        y = y[: len(pb)]
        r.update(board_acc=float(skm.accuracy_score(y, pb)),
                 board_f1_macro=float(skm.f1_score(y, pb, average="macro")),
                 board_mcc=float(skm.matthews_corrcoef(y, pb)))
        if host is not None:
            ph = host.reshape(len(host), -1).argmax(1)[: len(pb)]
            r.update(host_ref_acc=float(skm.accuracy_score(y, ph)), agreement_pct=float(100 * (pb == ph).mean()))
        if r["board_acc"] < 0.2:
            print("WARNING: board accuracy is near chance. Check the input layout (make_stm32_valset.py --layout).")

    print(json.dumps(r, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=2))
    if a.merge:
        p = Path(a.merge)
        meas = json.loads(p.read_text()) if p.exists() else {}
        entry = meas.setdefault("on_device", {}).setdefault(a.name, {})
        entry.update({k: v for k, v in dict(int8_board_acc=r.get("board_acc"), latency_ms=r.get("latency_ms"),
                                             latency_sd_ms=r.get("latency_sd_ms"),
                                             agreement_pct=r.get("agreement_pct")).items() if v is not None})
        entry["validate"] = r
        if r.get("st_edge_ai_version"):
            meas["st_edge_ai_version"] = r["st_edge_ai_version"]
        p.write_text(json.dumps(meas, indent=2))
        print("merged into", p)


if __name__ == "__main__":
    main()
