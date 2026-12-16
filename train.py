"""
Train any model on one fold of NCT-CRC-HE-100K, optionally with knowledge distillation,
then test the best checkpoint on the external CRC-VAL-HE-7K set.

Teacher / baseline:
  python train.py --model mambavision_t --fold 0 --seed 1 --data NCT-CRC-HE-100K --ext CRC-VAL-HE-7K
Student with distillation from a trained teacher:
  python train.py --model micropathmamba --fold 0 --seed 1 --teacher mambavision_t \
      --teacher-ckpt runs/mambavision_t/f0_s1/best.pt --data ... --ext ...
"""
from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import PatchDataset, all_metrics, eval_tf, get_device, list_folder, predict, save_json, train_tf
from models import build_model


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def per_class(df, total):
    """Stratified subset with `total` patches (smoke tests)."""
    k = min(max(1, total // 9), int(df.label.value_counts().min()))
    return df.groupby("label").sample(n=k, random_state=0)


def kd_loss(s_logits, t_logits, y, T=4.0, alpha=0.7, ls=0.1):
    ce = F.cross_entropy(s_logits, y, label_smoothing=ls)
    kl = F.kl_div(F.log_softmax(s_logits / T, 1), F.softmax(t_logits / T, 1), reduction="batchmean") * T * T
    return (1 - alpha) * ce + alpha * kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="NCT-CRC-HE-100K root")
    ap.add_argument("--ext", default=None, help="CRC-VAL-HE-7K root (external test)")
    ap.add_argument("--folds", default="folds.csv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--kd-T", type=float, default=4.0)
    ap.add_argument("--kd-alpha", type=float, default=0.7)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--limit-train", type=int, default=0, help="smoke test: use only N training patches")
    ap.add_argument("--limit-val", type=int, default=0, help="smoke test: use only N val/external patches")
    ap.add_argument("--resume", action="store_true",
                    help="save last.pt after every epoch and continue from it if present (Colab disconnects)")
    a = ap.parse_args()

    seed_all(a.seed)
    dev = get_device()
    print("device:", dev, flush=True)
    tag = f"{a.model}{'_kd-' + a.teacher if a.teacher else ''}"
    out = Path(a.out) / tag / f"f{a.fold}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    folds = pd.read_csv(a.folds)
    tr, va = folds[folds.fold != a.fold], folds[folds.fold == a.fold]
    if a.limit_train:
        tr = per_class(tr, a.limit_train)
        out = Path(a.out + "_smoke") / tag / f"f{a.fold}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    if a.limit_val:
        va = per_class(va, a.limit_val)
    dl_tr = DataLoader(PatchDataset(tr, train_tf(a.img)), a.bs, shuffle=True, num_workers=a.workers,
                       pin_memory=dev.type == "cuda", drop_last=True, persistent_workers=a.workers > 0)
    dl_va = DataLoader(PatchDataset(va, eval_tf(a.img)), a.bs * 2, num_workers=a.workers, pin_memory=dev.type == "cuda")

    model = build_model(a.model, 9, pretrained=not a.no_pretrained).to(dev)
    teacher = None
    if a.teacher:
        teacher = build_model(a.teacher, 9, pretrained=False)
        teacher.load_state_dict(torch.load(a.teacher_ckpt, map_location="cpu"))
        teacher.to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best, wait, hist, start = 1e9, 0, [], 0
    last = out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        best, wait, hist, start = ck["best"], ck["wait"], ck["hist"], ck["epoch"]
        random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"]); torch.set_rng_state(ck["rng_torch"])
        if torch.cuda.is_available() and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        print(f"resumed from {last} after epoch {start}", flush=True)
    for ep in range(start, a.epochs):
        if wait >= a.patience:   # a resumed run that had already stopped early
            break
        model.train(); t0 = time.time(); tl = 0.0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                logits = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(x)
                    loss = kd_loss(logits.float(), t_logits.float(), y, a.kd_T, a.kd_alpha)
                else:
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * x.size(0)
        probs, ys = predict(model, dl_va, dev)
        vloss = float(F.nll_loss(torch.log(torch.from_numpy(probs).clamp_min(1e-8)), torch.from_numpy(ys)))
        vacc = float((probs.argmax(1) == ys).mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(dl_tr.dataset), val_loss=vloss, val_acc=vacc,
                         sec=time.time() - t0))
        print(hist[-1], flush=True)
        if vloss < best:
            best, wait = vloss, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            wait += 1
        if a.resume:   # write to a temp file, then rename, so a disconnect mid-save never leaves a broken last.pt
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), best=best, wait=wait, hist=hist, epoch=ep + 1,
                            rng_py=random.getstate(), rng_np=np.random.get_state(), rng_torch=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                       out / "last.pt.tmp")
            os.replace(out / "last.pt.tmp", last)
        if wait >= a.patience:
            break
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    probs, ys = predict(model, dl_va, dev)
    np.savez_compressed(out / "val_preds.npz", probs=probs, labels=ys)
    res = {"internal_cv": all_metrics(probs, ys)}
    if a.ext:
        ext = list_folder(a.ext)
        if a.limit_val:
            ext = per_class(ext, a.limit_val)
        dl_ext = DataLoader(PatchDataset(ext, eval_tf(a.img)), a.bs * 2, num_workers=a.workers)
        p2, y2 = predict(model, dl_ext, dev)
        np.savez_compressed(out / "ext_preds.npz", probs=p2, labels=y2)
        res["external_7k"] = all_metrics(p2, y2)
    save_json({"args": vars(a), **res}, out / "metrics.json")
    if last.exists():
        last.unlink()   # the run is finished; best.pt and metrics.json are what the paper uses
    print({k: round(v["accuracy"], 4) for k, v in res.items()})


if __name__ == "__main__":
    main()
