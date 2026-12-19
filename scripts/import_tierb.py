"""Copy ST Edge AI `analyze` results (Tier B) into results/stm32_measurements.json.

The STM32 analysis is run on a Windows PC with ST Edge AI Core (`analyze_all.py` in the Tier-B work folder),
which writes one CSV row per ONNX model. This script reads those CSVs and fills the "deployability" block that
scripts/fill_manuscript.py (Tier B table) and scripts/make_figures.py (Tier B figure) read. Measured on-board
values in "on_device" are kept untouched.

python scripts/import_tierb.py --csv tierB/tierB_int8_small.csv tierB/tierB_vmamba.csv tierB/tierB_mambavision.csv
        [--json results/stm32_measurements.json] [--board STM32N6570-DK]

Rules
- One entry per architecture. The INT8 analysis is the deployable one, so an INT8 row wins over an FP32 row;
  an FP32 row is only kept as a note (e.g. "FP32 analyse: timeout after 3.5 h").
- A failed analysis is a result, not missing data: status "FAIL" plus the reason in "failure".
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

INTERNAL = ("flexMEM", "cpuRAM1", "cpuRAM2", "npuRAM3", "npuRAM4", "npuRAM5", "npuRAM6")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def memory_map(s: str) -> dict:
    """'cpuRAM2 w=0.00 a=1.00; octoFlash w=2.60 a=0.00' -> {'cpuRAM2': [0.0, 1.0], ...}"""
    out = {}
    for part in (s or "").split(";"):
        m = re.match(r"\s*(\w+)\s+w=([\d.]+)\s+a=([\d.]+)", part)
        if m:
            out[m.group(1)] = [float(m.group(2)), float(m.group(3))]
    return out


def short_ops(s: str, k: int = 4) -> str:
    """Keep the k most frequent fallback operators, drop Quantize/Dequantize (format conversions)."""
    ops = [p.strip() for p in (s or "").split(";") if p.strip()]
    ops = [o for o in ops if not o.startswith(("QuantizeLinear", "DequantizeLinear"))]
    return ", ".join(o.replace("(float)", "").replace(" x", "×") for o in ops[:k]) or "none"


def failure_reason(row: dict, log_dir: Path | None) -> str:
    err = row.get("error") or ""
    if "timeout" in err:
        return f"no result after {int(num(row.get('analyze_s')) or 0) / 3600:.1f} h (timeout)"
    if log_dir:
        log = log_dir / row["model"] / "stdout.log"
        if log.exists():
            m = re.search(r"INTERNAL ERROR:\s*(.+)", log.read_text(errors="replace"))
            if m:
                return "Neural-ART compiler internal error"
    return err or "analyze failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--json", default="results/stm32_measurements.json")
    ap.add_argument("--template", default="results_template/stm32_measurements.json")
    ap.add_argument("--logs", default=None, help="the Tier-B 'out' folder, to read compiler errors from stdout.log")
    ap.add_argument("--board", default="STM32N6570-DK")
    a = ap.parse_args()

    jp = Path(a.json)
    st = json.loads(jp.read_text()) if jp.exists() else json.loads(Path(a.template).read_text())
    st.pop("_how_to_use", None)
    dep = st.setdefault("deployability", {})
    log_dir = Path(a.logs) if a.logs else None

    rows = [r for f in a.csv for r in csv.DictReader(open(f, newline="", encoding="utf-8-sig"))]
    rows.sort(key=lambda r: r["model"].endswith("_int8"))           # INT8 rows applied last, so they win
    for r in rows:
        name, prec = re.match(r"(.+)_(int8|fp32)$", r["model"]).groups()
        if r.get("toolchain"):
            st["st_edge_ai_version"] = r["toolchain"].replace("ST Edge AI Core ", "").split(" ")[0]
        d = dep.setdefault(name, {})
        if prec == "fp32":
            d["note_fp32"] = "FP32 analyse: " + (failure_reason(r, log_dir) if r["status"] != "OK" else "OK")
            d.setdefault("status", "FAIL" if r["status"] != "OK" else "OK")
            continue
        mm = memory_map(r.get("memory_map"))
        ext_act = num(r.get("external_activations_MB"))
        d.update({
            "status": r["status"],
            "precision": "int8",
            "onnx_mb": num(r.get("onnx_MB")),
            "macc_m": num(r.get("macc_M")),
            "weights_mb": num(r.get("weights_MB")),
            "activations_mb": num(r.get("activations_MB")),
            "internal_activations_mb": None if not mm else round(sum(v[1] for k, v in mm.items() if k in INTERNAL), 3),
            "external_activations_mb": ext_act,
            "weights_internal": False if mm and any(k not in INTERNAL and v[0] > 0 for k, v in mm.items()) else d.get("weights_internal"),
            "fits_internal": None if ext_act is None else ext_act == 0,
            "memory_map": mm or None,
            "epochs_total": num(r.get("epochs_total")),
            "epochs_hw": num(r.get("epochs_hw")),
            "epochs_sw": num(r.get("epochs_sw")),
            "epochs_hybrid": num(r.get("epochs_hybrid")),
            "npu_epochs_pct": num(r.get("npu_epochs_pct")),
            "fallback_ops": short_ops(r.get("sw_hybrid_ops")) if r["status"] == "OK" else None,
            "fallback_ops_full": r.get("sw_hybrid_ops") or None,
            "analyze_s": num(r.get("analyze_s")),
        })
        if r["status"] != "OK":
            d["failure"] = failure_reason(r, log_dir)
            for k in ("weights_mb", "activations_mb", "npu_epochs_pct"):
                d[k] = None
    st["board"] = a.board
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(st, indent=1) + "\n")
    ok = sum(v.get("status") == "OK" for v in dep.values())
    print(f"{jp}: {len(dep)} models in deployability ({ok} OK, {sum(v.get('status') == 'FAIL' for v in dep.values())} FAIL), "
          f"ST Edge AI Core {st.get('st_edge_ai_version')}")


if __name__ == "__main__":
    main()
