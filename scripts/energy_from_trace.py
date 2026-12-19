"""
Energy per inference from a current trace (STLINK-V3PWR or X-NUCLEO-LPM01A, logged with
STM32CubeMonitor-Power and exported to CSV) recorded while stm32/energy_loop.c runs:
idle 1 s -> N back-to-back inferences -> idle 1 s.

The burst is found automatically (samples above idle + 50 % of the active-idle step) or given with
--t0/--t1. Reported:
  E_gross   = integral of V*I over the burst / N                (what the board draws per inference)
  E_net     = (integral over the burst - P_idle * T_burst) / N  (energy attributable to the inference)
  P_idle, P_active, T_burst / N (cross-check against the validate latency)

python scripts/energy_from_trace.py --csv trace.csv --voltage 3.3 --n 100 [--time-col 0 --current-col 1]
Current is assumed in A; use --current-scale 1e-3 for mA or 1e-6 for uA.
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--voltage", type=float, required=True, help="supply voltage of the measured rail (V)")
    ap.add_argument("--n", type=int, default=100, help="inferences in the burst")
    ap.add_argument("--time-col", type=int, default=0)
    ap.add_argument("--current-col", type=int, default=1)
    ap.add_argument("--current-scale", type=float, default=1.0)
    ap.add_argument("--fs", type=float, default=0, help="sampling rate (Hz) if the CSV has no time column")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--skiprows", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    d = np.loadtxt(a.csv, delimiter=",", skiprows=a.skiprows, ndmin=2)
    i = d[:, a.current_col] * a.current_scale
    t = np.arange(len(i)) / a.fs if a.fs else d[:, a.time_col]
    p = a.voltage * i
    if a.t0 is None:
        idle = np.percentile(p, 10)
        active = np.percentile(p, 90)
        on = np.flatnonzero(p > idle + 0.5 * (active - idle))
        t0, t1 = t[on[0]], t[on[-1]]
    else:
        t0, t1 = a.t0, a.t1
    burst = (t >= t0) & (t <= t1)
    quiet = ~burst
    e_burst = np.trapezoid(p[burst], t[burst])
    p_idle = float(np.median(p[quiet])) if quiet.any() else 0.0
    T = t1 - t0
    r = dict(n=a.n, burst_s=T, ms_per_inference=1e3 * T / a.n, p_idle_mW=1e3 * p_idle,
             p_active_mW=1e3 * float(np.mean(p[burst])),
             energy_gross_mJ=1e3 * e_burst / a.n, energy_net_mJ=1e3 * (e_burst - p_idle * T) / a.n,
             sample_rate_hz=float(1 / np.median(np.diff(t))))
    if r["sample_rate_hz"] < 50e3:
        print("WARNING: sampled below 50 kHz; short inferences may be under-resolved")
    print(json.dumps(r, indent=2))
    if a.out:
        open(a.out, "w").write(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
