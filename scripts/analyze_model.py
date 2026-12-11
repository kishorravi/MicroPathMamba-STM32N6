"""Qualitative and robustness evidence from trained checkpoints (needs the checkpoints and CRC-VAL-HE-7K).

Models are given as name=checkpoint; the first one is the main model (normally the distilled student).
  python scripts/analyze_model.py --data CRC-VAL-HE-7K --out paper/figures \
      --models micropathmamba=runs/micropathmamba_kd-mambavision_t/f0_s1/best.pt \
               mambavision_t=runs/mambavision_t/f0_s1/best.pt mobilenetv3_s=runs/mobilenetv3_s/f0_s1/best.pt \
      --labels "MicroPathMamba (KD)" "MambaVision-T" "MobileNetV3-S" \
      --tasks gradcam tsne ssm robustness errors

  gradcam     figA1  Grad-CAM per tissue class: student before/after the SSM stage, and every other model
  tsne        figA2  t-SNE of penultimate features (+ silhouette score and 5-NN accuracy in feature space)
  ssm         figA3  what the SSD-Mamba blocks mix: token-mixing maps of the centre token and the mixing distance
  robustness  figA4  accuracy under stain (HED), blur, JPEG, noise, brightness and contrast shifts, 5 severities
  errors      figA5  most confident mistakes of the main model (for the error-analysis paragraph)
Add --nonorm NCT-CRC-HE-100K-NONORM to also report accuracy on the non-normalised patches (stain robustness).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle as fs  # noqa: E402
from figstyle import CLASSES, plt  # noqa: E402
from common import MEAN, STD, eval_tf, get_device, list_folder  # noqa: E402
from models import build_model  # noqa: E402

CLASS_COLORS = plt.get_cmap("tab10").colors[:9]
CLASS_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">"]


# ------------------------------------------------------------------ data / models
def stratified(df, n, seed=0):
    k = max(1, n // 9)
    parts = [g.sample(n=min(k, len(g)), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).reset_index(drop=True)


def load_models(specs, labels, dev):
    out = []
    for i, s in enumerate(specs):
        name, ckpt = s.split("=", 1)
        m = build_model(name, 9, pretrained=False)
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        lab = labels[i] if labels and i < len(labels) else fs.label(name)
        out.append((name, lab, m.eval().to(dev)))
        print("loaded", lab, "from", ckpt)
    return out


def to_tensor(imgs, tf):
    return torch.stack([tf(im) for im in imgs])


def denorm(x):
    return (x.permute(1, 2, 0).cpu().numpy() * np.array(STD) + np.array(MEAN)).clip(0, 1)


@torch.no_grad()
def predict_imgs(m, imgs, tf, dev, bs=64):
    P = []
    for i in range(0, len(imgs), bs):
        P.append(torch.softmax(m(to_tensor(imgs[i:i + bs], tf).to(dev)).float(), 1).cpu())
    return torch.cat(P).numpy()


# ------------------------------------------------------------------ Grad-CAM
def last_spatial_module(m, dev):
    """The last module whose output is a spatial map (B,C,H,W or B,H,W,C with H=W>1)."""
    found = []
    hooks = [mod.register_forward_hook(lambda mod, i, o, n=n: found.append((n, tuple(o.shape)))
                                       if isinstance(o, torch.Tensor) and o.dim() == 4 and min(o.shape[2], o.shape[1]) > 1 else None)
             for n, mod in m.named_modules() if n]
    with torch.no_grad():
        m(torch.zeros(1, 3, 224, 224, device=dev))
    for h in hooks:
        h.remove()
    return found[-1][0]


class GradCAM:
    def __init__(self, m, layer):
        self.m, self.act, self.grad = m, None, None
        mod = dict(m.named_modules())[layer]
        self.h = [mod.register_forward_hook(self._fwd)]

    def _fwd(self, mod, i, o):
        self.act = o
        o.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x, cls=None):
        self.m.zero_grad()
        out = self.m(x)
        cls = out.argmax(1) if cls is None else cls
        out.gather(1, cls.view(-1, 1)).sum().backward()
        a, g = self.act, self.grad
        if a.shape[1] == a.shape[2] and a.shape[3] != a.shape[1]:     # NHWC (Swin-like)
            a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
        cam = torch.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8).view(-1, 1, 1)
        return cam.detach().cpu().numpy(), cls.cpu().numpy()

    def close(self):
        for h in self.h:
            h.remove()


def task_gradcam(models, df, tf, dev, out, idx, a):
    sub = stratified(df, 9 * a.per_class, seed=1)
    imgs = [Image.open(p).convert("RGB") for p in sub.path]
    x = to_tensor(imgs, tf).to(dev)
    cols = []   # (title, cams, preds)
    for name, lab, m in models:
        layers = [("ssm", f"{lab}\nafter SSM"), ("proj", f"{lab}\nbefore SSM")] \
            if name.startswith("micropathmamba") and len(getattr(m, "ssm", [])) else [(last_spatial_module(m, dev), lab)]
        for layer, title in layers:
            gc = GradCAM(m, layer); cams, preds = [], []
            for i in range(0, len(x), 16):
                c, p = gc(x[i:i + 16].clone().requires_grad_(True)); cams.append(c); preds.append(p)
            gc.close(); cols.append((title, np.concatenate(cams), np.concatenate(preds)))
    n = len(sub); rows_per_fig = 9 * a.per_class
    fig, ax = plt.subplots(rows_per_fig, 1 + len(cols), figsize=(1.05 * (1 + len(cols)), 1.05 * rows_per_fig))
    ax = np.atleast_2d(ax)
    for r in range(n):
        img = np.asarray(imgs[r].resize((224, 224))) / 255
        ax[r, 0].imshow(img); ax[r, 0].set_ylabel(CLASSES[sub.label[r]], fontsize=7, rotation=0, ha="right", va="center")
        for c, (title, cams, preds) in enumerate(cols):
            ax[r, c + 1].imshow(img); ax[r, c + 1].imshow(cams[r], cmap="inferno", alpha=.5, vmin=0, vmax=1)
            ok = preds[r] == sub.label[r]
            ax[r, c + 1].text(4, 20, CLASSES[preds[r]], fontsize=5.5, color="white", bbox=dict(fc="#00b894" if ok else "#ec4647", ec="none", pad=1))
            if r == 0:
                ax[r, c + 1].set_title(title, fontsize=5.5)
        if r == 0:
            ax[r, 0].set_title("H&E patch", fontsize=6)
    for a_ in ax.ravel():
        a_.set_xticks([]); a_.set_yticks([]); a_.grid(False)
        for s in a_.spines.values():
            s.set_visible(False)
    fs.save(fig, out, "figA1_gradcam", idx, "Grad-CAM on CRC-VAL-HE-7K patches, per tissue class (label box: prediction; green correct, red wrong). For the student, maps before and after the SSD-Mamba stage show how global token mixing changes the evidence used.")


# ------------------------------------------------------------------ features / t-SNE
def penultimate(m, x_loader, dev):
    lin = [mod for mod in m.modules() if isinstance(mod, nn.Linear)][-1]
    feats = []
    h = lin.register_forward_hook(lambda mod, i, o: feats.append(i[0].detach().float().cpu()))
    with torch.no_grad():
        for x in x_loader:
            m(x.to(dev))
    h.remove()
    return torch.cat(feats).numpy()


def task_tsne(models, df, tf, dev, out, idx, a, A):
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    sub = stratified(df, a.n_tsne, seed=2)
    imgs = [Image.open(p).convert("RGB") for p in sub.path]
    batches = [to_tensor(imgs[i:i + 64], tf) for i in range(0, len(imgs), 64)]
    y = sub.label.values
    fig, ax = plt.subplots(1, len(models), figsize=(2.4 * len(models), 2.6), squeeze=False)
    rows = []
    for k, (name, lab, m) in enumerate(models):
        f = penultimate(m, batches, dev)
        f = (f - f.mean(0)) / (f.std(0) + 1e-6)
        z = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(f)
        sil = silhouette_score(f, y); knn = cross_val_score(KNeighborsClassifier(5), f, y, cv=5).mean()
        rows.append(dict(model=lab, silhouette=sil, knn5_acc=knn, n=len(y)))
        for c in range(9):
            mm = y == c
            ax[0, k].scatter(z[mm, 0], z[mm, 1], s=2.5, color=CLASS_COLORS[c], marker=CLASS_MARKERS[c], lw=0, label=CLASSES[c], rasterized=True)
        ax[0, k].set_title(f"{lab}\nsilhouette {sil:.2f} · 5-NN {knn * 100:.1f}%", fontsize=6.5)
        ax[0, k].set_xticks([]); ax[0, k].set_yticks([]); ax[0, k].grid(False)
    ax[0, -1].legend(markerscale=3, fontsize=6, loc="center left", bbox_to_anchor=(1, .5))
    pd.DataFrame(rows).to_csv(A / "feature_space_quality.csv", index=False)
    fs.save(fig, out, "figA2_tsne_features", idx, f"t-SNE of penultimate-layer features for {len(y)} stratified CRC-VAL-HE-7K patches; silhouette score and 5-fold 5-NN accuracy quantify class separation in the original feature space.")


# ------------------------------------------------------------------ SSM token mixing
def mixer_matrices(mixer, x):
    """Recompute |decay ⊙ C Bᵀ| (b, heads, L, L) of an SSDMixer for input x (same maths as its forward)."""
    import torch.nn.functional as F
    u = mixer.in_proj(x); xs = F.silu(mixer.dw_ssm(u[:, : mixer.half]))
    p = mixer.bcdt(xs).flatten(2)
    Bm = p[:, : mixer.d_state].transpose(1, 2); Cm = p[:, mixer.d_state: 2 * mixer.d_state].transpose(1, 2)
    dt = mixer.dt_max * torch.sigmoid(p[:, 2 * mixer.d_state:])
    A = -torch.exp(mixer.A_log).view(1, -1, 1)
    c = torch.matmul(dt * A, mixer.tri)
    decay = torch.exp(-torch.abs(c.unsqueeze(-1) - c.unsqueeze(-2)))
    return (decay * torch.matmul(Cm, Bm.transpose(1, 2)).unsqueeze(1)).abs(), decay, dt


def task_ssm(models, df, tf, dev, out, idx, a, A):
    stu = [(n, lab, m) for n, lab, m in models if n.startswith("micropathmamba") and len(getattr(m, "ssm", []))]
    if not stu:
        print("  ssm: no MicroPathMamba model with SSM blocks"); return
    name, lab, m = stu[0]
    sub = stratified(df, 9 * 40, seed=3)
    x = to_tensor([Image.open(p).convert("RGB") for p in sub.path], tf).to(dev)
    mats = {}
    hooks = [blk.mixer.register_forward_hook(lambda mod, i, o, b=b: mats.setdefault(b, []).append(
        [t.detach().cpu() for t in mixer_matrices(mod, i[0])])) for b, blk in enumerate(m.ssm)]
    with torch.no_grad():
        for i in range(0, len(x), 32):
            m(x[i:i + 32])
    for h in hooks:
        h.remove()
    nb = len(mats); H = m.ssm[0].mixer.heads; side = int(round(np.sqrt(m.ssm[0].mixer.tokens)))
    coords = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1).reshape(-1, 2)
    dist = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))       # 2-D token distance
    seq = np.abs(np.arange(side * side)[:, None] - np.arange(side * side)[None])  # 1-D scan distance
    fig, ax = plt.subplots(nb, H + 1, figsize=(fs.DOUBLE, 1.8 * nb), squeeze=False, layout="constrained", gridspec_kw=dict(width_ratios=[1] * H + [1.3]))
    rows = []
    for b in range(nb):
        mix = torch.cat([t[0] for t in mats[b]]).numpy()             # (N, H, L, L)
        mix = mix / mix.sum(-1, keepdims=True).clip(1e-12)            # row-normalised mixing weights
        centre = (side * side) // 2
        for h in range(H):
            mp = mix[:, h, centre].mean(0).reshape(side, side)
            ax[b, h].imshow(mp, cmap=fs.SEQ_CMAP); ax[b, h].grid(False); ax[b, h].set_xticks([]); ax[b, h].set_yticks([])
            ax[b, h].scatter([side // 2], [side // 2], marker="+", color="#ec4647", s=30)
            d2, d1 = (mix[:, h] * dist).sum(-1).mean(), (mix[:, h] * seq).sum(-1).mean()
            ax[b, h].set_title(f"block {b + 1} head {h + 1}\nmean dist {d2:.2f} tok", fontsize=6)
            for c in range(9):
                cm = sub.label.values == c
                rows.append(dict(block=b + 1, head=h + 1, cls=CLASSES[c], mean_2d_distance=float((mix[cm, h] * dist).sum(-1).mean()),
                                 mean_scan_distance=float((mix[cm, h] * seq).sum(-1).mean())))
        dfb = pd.DataFrame([r for r in rows if r["block"] == b + 1]).groupby("cls").mean_2d_distance.mean().reindex(CLASSES)
        ax[b, H].barh(range(9), dfb.values, color="#257de0"); ax[b, H].set_yticks(range(9), CLASSES, fontsize=5.5)
        ax[b, H].invert_yaxis(); ax[b, H].set_xlabel("mean mixing dist. (tokens)", fontsize=6); ax[b, H].set_title(f"block {b + 1}, per class", fontsize=6); ax[b, H].grid(axis="y", visible=False)
    pd.DataFrame(rows).to_csv(A / "ssm_mixing_distance.csv", index=False)
    fs.save(fig, out, "figA3_ssm_token_mixing", idx, f"What the SSD-Mamba blocks of {lab} mix on CRC-VAL-HE-7K: row-normalised |decay ⊙ CBᵀ| weights from the centre token of the 7×7 grid (mean over 360 patches) per block and head, with the weighted mean 2-D distance of mixing per tissue class (right). The 49 tokens are scanned row by row, so mixing reaches furthest along the scan direction.")


# ------------------------------------------------------------------ robustness
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)


def hed_jitter(img, s, rng):
    x = np.asarray(img, float) / 255
    od = -np.log(np.clip(x, 1e-6, 1)) @ HED_FROM_RGB
    od = od * rng.uniform(1 - s, 1 + s, 3) + rng.uniform(-s, s, 3) * .05
    return Image.fromarray((np.clip(np.exp(-(od @ RGB_FROM_HED)), 0, 1) * 255).astype(np.uint8))


def perturb(img, kind, sev, rng):
    if sev == 0:
        return img
    if kind == "HED stain":
        return hed_jitter(img, [0, .1, .2, .35, .5][sev], rng)
    if kind == "Gaussian blur":
        return img.filter(ImageFilter.GaussianBlur([0, .5, 1, 1.5, 2.5][sev]))
    if kind == "JPEG":
        b = io.BytesIO(); img.save(b, "JPEG", quality=[100, 80, 50, 25, 10][sev]); return Image.open(b).convert("RGB")
    if kind == "Gaussian noise":
        x = np.asarray(img, float) + rng.normal(0, [0, 5, 10, 20, 35][sev], np.asarray(img).shape)
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    if kind == "Brightness":
        return ImageEnhance.Brightness(img).enhance([1, 1.1, 1.2, 1.35, 1.5][sev])
    if kind == "Contrast":
        return ImageEnhance.Contrast(img).enhance([1, .9, .75, .6, .45][sev])
    raise KeyError(kind)


KINDS = ["HED stain", "Gaussian blur", "JPEG", "Gaussian noise", "Brightness", "Contrast"]


def task_robustness(models, df, tf, dev, out, idx, a, A):
    sub = stratified(df, a.n_robust, seed=4)
    base = [Image.open(p).convert("RGB") for p in sub.path]; y = sub.label.values
    rows = []
    for kind in KINDS:
        for sev in range(5):
            rng = np.random.default_rng(sev)
            imgs = [perturb(im, kind, sev, rng) for im in base]
            for name, lab, m in models:
                acc = float((predict_imgs(m, imgs, tf, dev).argmax(1) == y).mean())
                rows.append(dict(model=lab, perturbation=kind, severity=sev, accuracy=acc))
            print("  robustness", kind, sev)
    if a.nonorm:
        nn_df = stratified(list_folder(a.nonorm), a.n_robust, seed=5)
        imgs = [Image.open(p).convert("RGB") for p in nn_df.path]
        for name, lab, m in models:
            rows.append(dict(model=lab, perturbation="NONORM (no stain normalisation)", severity=-1,
                             accuracy=float((predict_imgs(m, imgs, tf, dev).argmax(1) == nn_df.label.values).mean())))
    df_r = pd.DataFrame(rows); df_r.to_csv(A / "robustness.csv", index=False)
    fig, ax = plt.subplots(2, 3, figsize=(fs.DOUBLE, 3.8), sharey=True)
    pal = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ec4647"]
    for k, kind in enumerate(KINDS):
        a_ = ax.ravel()[k]
        for j, (name, lab, m) in enumerate(models):
            d = df_r[(df_r.model == lab) & (df_r.perturbation == kind)]
            a_.plot(d.severity, d.accuracy * 100, marker="o*sD^v"[j % 6], color=pal[j % 6], label=lab, ms=4 if j else 7)
        a_.set(title=kind, xticks=range(5)); a_.set_xlabel("severity", fontsize=7)
    for a_ in ax[:, 0]:
        a_.set_ylabel("Accuracy (%)")
    ax[0, 0].legend(fontsize=6, loc="lower left")
    summ = df_r[df_r.severity > 0].groupby("model").accuracy.mean().rename("mean_corrupted_acc").to_frame()
    summ["clean_acc"] = df_r[df_r.severity == 0].groupby("model").accuracy.mean()
    summ["relative_robustness"] = summ.mean_corrupted_acc / summ.clean_acc
    summ.to_csv(A / "robustness_summary.csv")
    fs.save(fig, out, "figA4_robustness", idx, f"Accuracy on {len(y)} stratified CRC-VAL-HE-7K patches under increasing stain (HED-space), blur, JPEG, noise, brightness and contrast perturbations (severity 0 = clean).")


# ------------------------------------------------------------------ errors
def task_errors(models, df, tf, dev, out, idx, a, A):
    name, lab, m = models[0]
    imgs = None
    pz = Path(a.preds) if a.preds else None
    if pz and pz.exists():
        d = np.load(pz); p, y = d["probs"], d["labels"]; paths = df.path.values
        assert len(paths) == len(y), "preds file does not match --data order"
    else:
        sub = stratified(df, a.n_robust, seed=6); paths = sub.path.values; y = sub.label.values
        imgs = [Image.open(q).convert("RGB") for q in paths]; p = predict_imgs(m, imgs, tf, dev)
    wrong = np.where(p.argmax(1) != y)[0]
    top = wrong[np.argsort(-p[wrong].max(1))][:24]
    pd.DataFrame(dict(path=paths[top], true=[CLASSES[i] for i in y[top]], pred=[CLASSES[i] for i in p[top].argmax(1)],
                      conf=p[top].max(1))).to_csv(A / "most_confident_errors.csv", index=False)
    fig, ax = plt.subplots(3, 8, figsize=(fs.DOUBLE, 3.1))
    for k, a_ in enumerate(ax.ravel()):
        a_.axis("off")
        if k < len(top):
            i = top[k]; a_.imshow(Image.open(paths[i]).convert("RGB"))
            a_.set_title(f"{CLASSES[y[i]]}→{CLASSES[p[i].argmax()]} ({p[i].max() * 100:.0f}%)", fontsize=5.5)
    fs.save(fig, out, "figA5_confident_errors", idx, f"The most confident mistakes of {lab} on CRC-VAL-HE-7K (true → predicted, confidence); several are ambiguous or mixed-tissue patches.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CRC-VAL-HE-7K root")
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint, main model first")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--tasks", nargs="+", default=["gradcam", "tsne", "ssm", "robustness", "errors"])
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--results", default="results")
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--n-tsne", type=int, default=1800)
    ap.add_argument("--n-robust", type=int, default=900)
    ap.add_argument("--preds", default=None, help="ext_preds.npz of the main model, for the error gallery over all 7K")
    ap.add_argument("--nonorm", default=None, help="NCT-CRC-HE-100K-NONORM root (optional stain-robustness set)")
    a = ap.parse_args()
    fs.setup(); dev = get_device(); torch.manual_seed(0)
    out = Path(a.out); A = Path(a.results) / "analysis"; A.mkdir(parents=True, exist_ok=True)
    models = load_models(a.models, a.labels, dev)
    df = list_folder(a.data); tf = eval_tf(224); idx = []
    tasks = dict(gradcam=lambda: task_gradcam(models, df, tf, dev, out, idx, a),
                 tsne=lambda: task_tsne(models, df, tf, dev, out, idx, a, A),
                 ssm=lambda: task_ssm(models, df, tf, dev, out, idx, a, A),
                 robustness=lambda: task_robustness(models, df, tf, dev, out, idx, a, A),
                 errors=lambda: task_errors(models, df, tf, dev, out, idx, a, A))
    for t in a.tasks:
        print("==", t); tasks[t]()
    md = out / "FIGURES_ANALYSIS.md"
    md.write_text("# Checkpoint analysis figures (scripts/analyze_model.py)\n\n" + "\n".join(f"- **{n}**: {c}" for n, c in idx) + "\n")
    fs.write_tex(out, idx, "analyze_model_qualitative.tex")
    json.dump(dict(models=a.models, labels=a.labels, data=a.data), open(A / "analyze_model_args.json", "w"), indent=1)


if __name__ == "__main__":
    main()
