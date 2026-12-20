"""
Train several small models on the SAME batches in one process (one data pipeline, K models).

Why: on Kaggle (4 vCPU) every small model in this study trains at ~310 s/epoch whatever its size
(MicroPathMamba 315 s, MobileNetV4-S 306 s, EfficientNet-Lite0 323 s): the JPEG/TIFF decode and
augmentation on the CPU is the bottleneck, not the GPU. Decoding each batch once and stepping K
models on it costs little more than one run, and every model in a pack sees identical batches in
identical order, which makes the comparisons paired (McNemar / paired t-test in scripts/stats.py).

Each model keeps its own optimiser, one-cycle schedule, AMP scaler, early stopping and best.pt,
with exactly the hyper-parameters of train.py. Outputs go to the same place as train.py,
<out>/<model><suffix>/f<fold>_s<seed>/, so stats.py / fill_manuscript.py read them unchanged.

Seeding: the training order comes from a generator seeded with --seed alone, and every model is
initialised right after torch.manual_seed(--seed), so a (fold, seed) cell gives the same batches
and the same initial weights whichever pack a model is in.

  python train_pack.py --models micropathmamba micropathmamba_b1 micropathmamba_n4 micropathmamba_n8 \
      --fold 0 --seed 1 --data NCT-CRC-HE-100K --ext CRC-VAL-HE-7K

Models whose metrics.json already exists are skipped. With --deadline the pack saves its state and
exits 75 before the session ends; rerun the same command to resume.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import PatchDataset, all_metrics, environment_info, eval_tf, get_device, list_folder, save_json, train_tf
from models import build_model
from train import per_class, seed_all


@torch.no_grad()
def predict_all(models, loader, dev, mem=torch.contiguous_format):
    """One pass over the loader, softmax outputs of every model."""
    for m in models.values():
        m.eval()
    P, Y = {k: [] for k in models}, []
    for x, y in loader:
        x = x.to(dev, non_blocking=True).contiguous(memory_format=mem)
        for k, m in models.items():
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                P[k].append(torch.softmax(m(x).float(), 1).cpu())
        Y.append(y)
    ys = torch.cat(Y).numpy()
    return {k: torch.cat(v).numpy() for k, v in P.items()}, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ext", default=None)
    ap.add_argument("--folds", default="folds.csv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--select", choices=["loss", "acc", "last"], default="loss")
    ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--channels-last", type=int, default=1, help="NHWC memory format on CUDA (faster depthwise convs)")
    ap.add_argument("--log-every", type=int, default=200, help="print seconds per step every N steps")
    a = ap.parse_args()

    dev = get_device()
    torch.backends.cudnn.benchmark = True            # fixed 224x224 shapes: let cuDNN pick the fastest kernels
    mem = torch.channels_last if (a.channels_last and dev.type == "cuda") else torch.contiguous_format
    print("device:", dev, "| pack:", a.models, flush=True)
    root = Path(a.out + ("_smoke" if a.limit_train else ""))
    outs = {k: root / f"{k}{a.suffix}" / f"f{a.fold}_s{a.seed}" for k in a.models}
    todo = [k for k in a.models if not (outs[k] / "metrics.json").exists()]
    for k in set(a.models) - set(todo):
        print(f"skip {k}: {outs[k] / 'metrics.json'} exists", flush=True)
    if not todo:
        return
    for k in todo:
        outs[k].mkdir(parents=True, exist_ok=True)
    pack_id = hashlib.md5(" ".join(sorted(todo)).encode()).hexdigest()[:8]
    last = root / "_packs" / f"f{a.fold}_s{a.seed}{a.suffix}_{pack_id}.pt"
    last.parent.mkdir(parents=True, exist_ok=True)

    seed_all(a.seed)
    folds = pd.read_csv(a.folds)
    tr, va = folds[folds.fold != a.fold], folds[folds.fold == a.fold]
    if a.limit_train:
        tr = per_class(tr, a.limit_train)
    if a.limit_val:
        va = per_class(va, a.limit_val)
    gen = torch.Generator().manual_seed(a.seed)     # batch order depends on the seed only
    dl_tr = DataLoader(PatchDataset(tr, train_tf(a.img)), a.bs, shuffle=True, num_workers=a.workers, generator=gen,
                       pin_memory=dev.type == "cuda", drop_last=True, persistent_workers=a.workers > 0)
    dl_va = DataLoader(PatchDataset(va, eval_tf(a.img)), a.bs * 2, num_workers=a.workers,
                       pin_memory=dev.type == "cuda")
    steps = a.epochs * len(dl_tr)

    models, opts, scheds, scalers = {}, {}, {}, {}
    for k in todo:
        torch.manual_seed(a.seed)                    # same init for a model whatever pack it is in
        models[k] = build_model(k, 9, pretrained=not a.no_pretrained).to(dev, memory_format=mem)
        opts[k] = torch.optim.AdamW(models[k].parameters(), lr=a.lr, weight_decay=a.wd)
        scheds[k] = torch.optim.lr_scheduler.OneCycleLR(opts[k], a.lr, total_steps=steps, pct_start=0.05)
        scalers[k] = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    state = {k: dict(best=1e9, wait=0, hist=[], stopped=False) for k in todo}
    start_ep = 0
    if last.exists():
        st = torch.load(last, map_location="cpu", weights_only=False)
        for k in todo:
            models[k].load_state_dict(st["model"][k]); opts[k].load_state_dict(st["opt"][k])
            scheds[k].load_state_dict(st["sched"][k]); scalers[k].load_state_dict(st["scaler"][k])
        state, start_ep = st["state"], st["epoch"]
        torch.set_rng_state(st["rng_cpu"]); gen.set_state(st["rng_gen"])
        if dev.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(st["rng_cuda"])
        print(f"resumed pack from {last} after epoch {start_ep}", flush=True)

    for ep in range(start_ep, a.epochs):
        active = [k for k in todo if not state[k]["stopped"]]
        if not active:
            break
        for k in active:
            models[k].train()
        t0 = time.time()
        tl = {k: torch.zeros((), device=dev) for k in active}   # summed on the GPU: no per-step host sync
        for step, (x, y) in enumerate(dl_tr, 1):
            x, y = x.to(dev, non_blocking=True).contiguous(memory_format=mem), y.to(dev, non_blocking=True)
            for k in active:
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    loss = F.cross_entropy(models[k](x).float(), y, label_smoothing=a.ls)
                opts[k].zero_grad(set_to_none=True)
                scalers[k].scale(loss).backward()
                scalers[k].unscale_(opts[k]); nn.utils.clip_grad_norm_(models[k].parameters(), 5.0)
                scalers[k].step(opts[k]); scalers[k].update(); scheds[k].step()
                tl[k] += loss.detach() * x.size(0)
            if a.log_every and step % a.log_every == 0:
                print(f"  epoch {ep + 1} step {step}/{len(dl_tr)}: {(time.time() - t0) / step:.3f} s/step", flush=True)
        tl = {k: float(v) for k, v in tl.items()}
        sec = time.time() - t0
        probs, ys = predict_all({k: models[k] for k in active}, dl_va, dev, mem)
        for k in active:
            s = state[k]
            vloss = float(F.nll_loss(torch.log(torch.from_numpy(probs[k]).clamp_min(1e-8)), torch.from_numpy(ys)))
            vacc = float((probs[k].argmax(1) == ys).mean())
            # sec = wall time of the shared epoch (all models in the pack), not of this model alone
            s["hist"].append(dict(epoch=ep + 1, train_loss=tl[k] / len(dl_tr.dataset), val_loss=vloss,
                                  val_acc=vacc, sec=sec, pack_size=len(active)))
            print(k, s["hist"][-1], flush=True)
            score = {"loss": vloss, "acc": -vacc, "last": -float(ep)}[a.select]
            if score < s["best"]:
                s["best"], s["wait"] = score, 0
                torch.save(models[k].state_dict(), outs[k] / "best.pt")
            else:
                s["wait"] += 1
                s["stopped"] = a.patience > 0 and s["wait"] >= a.patience
        torch.save(dict(model={k: models[k].state_dict() for k in todo}, opt={k: opts[k].state_dict() for k in todo},
                        sched={k: scheds[k].state_dict() for k in todo},
                        scaler={k: scalers[k].state_dict() for k in todo}, state=state, epoch=ep + 1,
                        rng_cpu=torch.get_rng_state(), rng_gen=gen.get_state(),
                        rng_cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else None), last)
        if a.deadline and ep + 1 < a.epochs:
            need = 1.15 * max(h["sec"] for h in state[active[0]]["hist"][-3:]) + 600 * len(todo) / 3
            if time.time() + need > a.deadline:
                print(f"TIME BUDGET: stopping after epoch {ep + 1}/{a.epochs}; rerun the same command to resume",
                      flush=True)
                sys.exit(75)

    # final evaluation of each model's best.pt: internal fold, then external set, one pass each
    for k in todo:
        pd.DataFrame(state[k]["hist"]).to_csv(outs[k] / "history.csv", index=False)
        models[k].load_state_dict(torch.load(outs[k] / "best.pt", map_location=dev))
    pv, yv = predict_all(models, dl_va, dev, mem)
    pe = ye = None
    if a.ext:
        ext = list_folder(a.ext)
        if a.limit_val:
            ext = per_class(ext, a.limit_val)
        dl_ext = DataLoader(PatchDataset(ext, eval_tf(a.img)), a.bs * 2, num_workers=a.workers)
        pe, ye = predict_all(models, dl_ext, dev, mem)
    for k in todo:
        np.savez_compressed(outs[k] / "val_preds.npz", probs=pv[k], labels=yv)
        res = {"internal_cv": all_metrics(pv[k], yv)}
        if pe is not None:
            np.savez_compressed(outs[k] / "ext_preds.npz", probs=pe[k], labels=ye)
            res["external_7k"] = all_metrics(pe[k], ye)
        args = {**vars(a), "model": k, "pack": a.models, "teacher": None}
        save_json({"args": args, **res}, outs[k] / "metrics.json")
        save_json(environment_info(), outs[k] / "env.json")
        print(k, {r: round(v["accuracy"], 4) for r, v in res.items()}, flush=True)
    last.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
