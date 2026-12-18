"""
Why does the distilled student trail the student trained without distillation?

Compares three runs on the same patches (saved ext_preds.npz / val_preds.npz) and history.csv:
  teacher, student without KD, student with KD.
Reports: paired accuracy difference with bootstrap CI and exact McNemar test, the same test with each
class left out (is the gap one class?), per-class recall, top confusions, agreement with the teacher,
whether the KD student copies the teacher's errors, confidence/entropy, and which epoch each checkpoint
came from (early stopping on validation loss can cut a one-cycle schedule short).

python scripts/kd_diagnostics.py --runs runs --teacher mambavision_t --student micropathmamba \
    --kd micropathmamba_kd-mambavision_t --run f0_s1 --out results/kd_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def mcnemar_exact(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(cs, ck, rng, n_boot=5000):
    b, c = int(np.sum(cs & ~ck)), int(np.sum(~cs & ck))
    idx = rng.integers(0, len(cs), (n_boot, len(cs)))
    d = cs[idx].mean(1) - ck[idx].mean(1)
    return dict(acc_nokd=float(cs.mean()), acc_kd=float(ck.mean()), diff_pp=float(100 * (cs.mean() - ck.mean())),
                ci95_pp=[float(100 * np.percentile(d, 2.5)), float(100 * np.percentile(d, 97.5))],
                nokd_only_correct=b, kd_only_correct=c, mcnemar_p=mcnemar_exact(b, c))


def top_confusions(y, p, k=6):
    cm = np.zeros((9, 9), int)
    np.add.at(cm, (y, p), 1)
    np.fill_diagonal(cm, 0)
    flat = np.argsort(-cm.ravel())[:k]
    return [(CLASSES[i // 9], CLASSES[i % 9], int(cm.ravel()[i])) for i in flat]


def checkpoint_epoch(hist: Path):
    if not hist.exists():
        return None
    h = pd.read_csv(hist)
    best = int(h.loc[h.val_loss.idxmin(), "epoch"])
    return dict(best_epoch=best, last_epoch=int(h.epoch.max()), stopped_early=bool(h.epoch.max() < 30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--teacher", default="mambavision_t")
    ap.add_argument("--student", default="micropathmamba")
    ap.add_argument("--kd", default="micropathmamba_kd-mambavision_t")
    ap.add_argument("--run", default="f0_s1")
    ap.add_argument("--out", default="results/kd_diagnostics.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    names = dict(teacher=a.teacher, nokd=a.student, kd=a.kd)
    report = {"checkpoints": {k: checkpoint_epoch(Path(a.runs) / v / a.run / "history.csv") for k, v in names.items()}}

    for split in ("ext", "val"):
        R = {k: np.load(Path(a.runs) / v / a.run / f"{split}_preds.npz") for k, v in names.items()}
        y = R["teacher"]["labels"]
        assert all((R[k]["labels"] == y).all() for k in R), "runs were evaluated on different patches"
        P = {k: R[k]["probs"] for k in R}
        pr = {k: P[k].argmax(1) for k in R}
        ok = {k: pr[k] == y for k in R}
        rep = {"n": int(len(y)), "paired_nokd_vs_kd": paired(ok["nokd"], ok["kd"], rng)}
        rep["accuracy"] = {k: float(ok[k].mean()) for k in R}
        rep["leave_one_class_out"] = {
            CLASSES[c]: paired(ok["nokd"][y != c], ok["kd"][y != c], rng, 1000) for c in range(9)}
        rep["per_class_recall"] = {CLASSES[c]: {k: float(ok[k][y == c].mean()) for k in R} for c in range(9)}
        rep["top_confusions"] = {k: top_confusions(y, pr[k]) for k in R}
        tw = ~ok["teacher"]
        rep["teacher_agreement"] = {k: dict(
            agree=float((pr[k] == pr["teacher"]).mean()),
            copies_teacher_error=float((pr[k][tw] == pr["teacher"][tw]).mean()) if tw.any() else None,
            wrong_where_teacher_right=float((~ok[k][~tw]).mean()),
        ) for k in ("nokd", "kd")}
        rep["confidence"] = {k: dict(
            mean_max_prob=float(P[k].max(1).mean()),
            entropy=float(-(P[k] * np.log(P[k].clip(1e-12))).sum(1).mean()),
            nll=float(-np.log(P[k][np.arange(len(y)), y].clip(1e-8)).mean())) for k in R}
        lt = np.log(P["teacher"].clip(1e-12))
        rep["teacher_soft_targets"] = {}
        for T in (1, 2, 4):
            q = np.exp(lt / T); q /= q.sum(1, keepdims=True)
            rep["teacher_soft_targets"][f"T={T}"] = dict(mean_max=float(q.max(1).mean()),
                                                         mean_second=float(np.sort(q, 1)[:, -2].mean()))
        # the KD student's errors that neither the teacher nor the no-KD student make
        only = ~ok["kd"] & ok["nokd"] & ok["teacher"]
        rep["kd_only_errors"] = {"count": int(only.sum()), "by_true_class": {
            CLASSES[c]: int(np.sum(only & (y == c))) for c in range(9) if np.sum(only & (y == c))}}
        report[split] = rep

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))

    e = report["ext"]
    pe = e["paired_nokd_vs_kd"]
    print(f"external: no-KD {100 * pe['acc_nokd']:.2f}%  KD {100 * pe['acc_kd']:.2f}%  "
          f"diff {pe['diff_pp']:+.2f} pp, 95% CI [{pe['ci95_pp'][0]:.2f}, {pe['ci95_pp'][1]:.2f}], "
          f"McNemar p={pe['mcnemar_p']:.1e}")
    for c, r in e["leave_one_class_out"].items():
        print(f"  without {c:4s}: diff {r['diff_pp']:+.2f} pp, p={r['mcnemar_p']:.2g}")
    print("checkpoints:", report["checkpoints"])
    print("KD-only errors:", e["kd_only_errors"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
