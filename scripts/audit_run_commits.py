"""Recover the git commit and working-tree status of finished runs from the saved Kaggle session outputs.

python scripts/audit_run_commits.py --outputs <dir>   # one folder per session, from `kaggle kernels output`

Runs trained before train.py recorded its commit (see common.git_info) wrote none. Each Kaggle session, however, saved
its clone of this repository with .git, so the commit is the one that was cloned, and the working tree is clean when
every tracked file still has the blob hash of that commit. Writes provenance/run_commits.csv. Rows for Colab and packed
runs, whose clones were not saved, come from INFERRED below and say how the commit was derived.
"""
import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ["micropathmamba-train", "micropathmamba-train-2", "micropathmamba-train-3", "micropathmamba-train-4",
            "micropathmamba-tier-a1", "micropathmamba-tier-a2"]          # in the order in which they ran
MAIN = "864030462e0b3d7b98f98a346d48744175c40301"
INFERRED = [
    ("swin_t/f0_s1", "Colab A100", MAIN, "not recorded", "inferred: the notebook clones main, whose tip was this commit from "
     "2026-12-19 10:01 UTC on; the session started about 16:38 UTC (its deadline minus 23.5 h), and metrics.json has the "
     "arguments added by this commit"),
    ("resnet50/f0_s1", "Colab A100", MAIN, "not recorded", "inferred: same session as swin_t"),
    ("packed runs, seed 3: f2 pack A, f0 b1/n4/n8/n32/h2 (10 runs)", "Kaggle T4 x2",
     "b710a8f", "not recorded", "inferred: tip of the cloned branch at the session start, 2026-12-21 12:47 UTC (deadline in "
     "metrics.json minus 11.5 h)"),
    ("packed runs, seed 3: the other 14 runs", "Kaggle T4 x2", "", "not recorded",
     "unknown: branch claude/project-thread-jjj7f8, between b710a8f (2026-12-21) and 37495a5 (2026-12-22)"),
    ("packed runs, seeds 1 and 2 (48 runs)", "Colab L4 and A100", "", "not recorded",
     "unknown: branch claude/project-thread-jjj7f8; the 34 runs without env.json predate ee5d7e4"),
    ("INT8 quantization and calibration selection, 2026-12-19 17:02 to 17:38 UTC", "CPU container", "843c45e", "dirty",
     "known from the commit times: the scripts were run before they were committed, between 843c45e (16:39) and a447a79 "
     "(17:50). The files as run are in provenance/calibration_selection/; quantize_onnx.py there equals commit 5f66cbe"),
]


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clone_state(repo):
    """(commit, list of tracked files that differ from it) of a saved clone; reads files only, runs nothing in it."""
    commit = (repo / ".git/logs/HEAD").read_text().split()[1]
    tree = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", commit], capture_output=True, text=True, check=True)
    changed = []
    for line in tree.stdout.splitlines():
        meta, name = line.split("\t")
        f = repo / name
        data = f.read_bytes() if f.is_file() else None
        if data is None or hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != meta.split()[2]:
            changed.append(name)
    return commit, changed, len(tree.stdout.splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True)
    a = ap.parse_args()
    trained, last, clean = {}, {}, {}
    for s in SESSIONS:
        d = Path(a.outputs) / s
        commit, changed, n = clone_state(d / "MicroPathMamba-STM32N6")
        clean[s] = (commit, changed)
        print(f"{s}: {commit[:7]}, {n} tracked files, changed: {changed or 'none'}")
        for run in sorted((d / "runs").glob("*/f*_s*")):
            key, h = f"{run.parent.name}/{run.name}", sha256(run / "best.pt")
            done = (run / "metrics.json").exists()
            if last.get(key) != (h, done):       # copied unchanged from the session before otherwise
                trained.setdefault(key, []).append(s)
                last[key] = (h, done)
    rows = []
    for key, sessions in sorted(trained.items()):
        assert last[key][1], f"{key} is not finished"
        commits = list(dict.fromkeys(clean[s][0] for s in sessions))
        dirty = "dirty" if any(clean[s][1] for s in sessions) else "clean"
        rows.append((key, "Kaggle T4: " + ", ".join(sessions), " then ".join(commits), dirty,
                     "verified: every tracked file of the saved clone has the blob hash of the commit", last[key][0]))
    stain = Path(a.outputs) / "micropathmamba-stain-robustness/code"
    if stain.exists():
        commit, changed, _ = clone_state(stain)
        rows.append(("stain robustness evaluation (13 checkpoints and INT8 graphs)", "Kaggle: micropathmamba-stain-robustness", commit,
                     "dirty" if changed else "clean", "verified: as above", ""))
    rows += [(*r, "") for r in INFERRED]
    with open(ROOT / "provenance/run_commits.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run", "sessions", "commit", "working_tree", "evidence", "checkpoint_sha256"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
