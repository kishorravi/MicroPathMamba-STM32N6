"""Shared data loading, transforms and metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn import metrics as skm
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def list_folder(root: str | Path) -> pd.DataFrame:
    """Kather-style folder: root/<CLASS>/*.tif -> DataFrame(path, label)."""
    rows = []
    for ci, c in enumerate(CLASSES):
        d = Path(root) / c
        if not d.exists():
            raise FileNotFoundError(f"missing class folder {d}")
        rows += [(str(p), ci) for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXT]
    return pd.DataFrame(rows, columns=["path", "label"])


def train_tf(img=224):
    return T.Compose([
        T.RandomResizedCrop(img, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation((90, 90))], p=0.5),
        T.ColorJitter(0.1, 0.1, 0.1, 0.05),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


def eval_tf(img=224):
    return T.Compose([T.Resize((img, img)), T.ToTensor(), T.Normalize(MEAN, STD)])


class PatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf):
        self.paths, self.labels, self.tf = df["path"].tolist(), df["label"].tolist(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins=15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(ece)


def all_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    pred = probs.argmax(1)
    cm = skm.confusion_matrix(labels, pred, labels=range(len(CLASSES)))
    tn = cm.sum() - (cm.sum(0) + cm.sum(1) - np.diag(cm))
    fp = cm.sum(0) - np.diag(cm)
    out = {
        "accuracy": skm.accuracy_score(labels, pred),
        "balanced_accuracy": skm.balanced_accuracy_score(labels, pred),
        "precision_macro": skm.precision_score(labels, pred, average="macro", zero_division=0),
        "recall_macro": skm.recall_score(labels, pred, average="macro", zero_division=0),
        "f1_macro": skm.f1_score(labels, pred, average="macro", zero_division=0),
        "f1_weighted": skm.f1_score(labels, pred, average="weighted", zero_division=0),
        "specificity_macro": float(np.mean(tn / np.maximum(tn + fp, 1))),
        "mcc": skm.matthews_corrcoef(labels, pred),
        "kappa": skm.cohen_kappa_score(labels, pred),
        "auc_macro_ovr": skm.roc_auc_score(labels, probs, multi_class="ovr", average="macro"),
        "ece": ece_score(probs, labels),
        "per_class_f1": dict(zip(CLASSES, skm.f1_score(labels, pred, average=None, zero_division=0).round(4).tolist())),
        "confusion_matrix": cm.tolist(),
    }
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def get_device() -> torch.device:
    """CUDA (NVIDIA) > MPS (Apple Silicon GPU) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device, amp=True):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        P.append(torch.softmax(logits.float(), 1).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def load_folds(path: str | Path, data: str | Path | None = None) -> pd.DataFrame:
    """Read a fold file (.csv or .csv.gz). Paths that do not exist here are re-rooted to <data>/<CLASS>/<file>.

    provenance/folds/folds.csv.gz holds the paths of the training machine, so pass --data to use it elsewhere.
    """
    df = pd.read_csv(path)
    if data is not None and not Path(df.path[0]).exists():
        df["path"] = [str(Path(data, *p.replace("\\", "/").split("/")[-2:])) for p in df.path]
        missing = [p for p in df.path if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} files of {path} are not in {data}, e.g. {missing[0]}")
    return df


def git_info() -> dict:
    """Commit and working-tree status of the code behind a run (untracked files are listed, not counted as dirty)."""
    import subprocess

    def git(*cmd):
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), *cmd], capture_output=True,
                              text=True, timeout=30, check=True).stdout
    try:
        status = git("status", "--porcelain").splitlines()
        changed = [x for x in status if not x.startswith("??")]
        info = {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(changed), "changed_files": changed,
                "untracked_files": [x[3:] for x in status if x.startswith("??")]}
        if changed:                              # enough to rebuild the exact code from the commit
            info["diff"] = git("diff", "HEAD")
        return info
    except Exception as e:                       # no git, or not a clone: say so instead of guessing
        return {"commit": None, "dirty": None, "error": repr(e)}


def environment_info() -> dict:
    """Code version, software and hardware behind a run; saved as env.json next to metrics.json."""
    import platform
    import subprocess
    import sys
    info = {"git": git_info(), "argv": sys.argv,
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for mod in ["torchvision", "timm", "numpy", "onnx", "onnxruntime", "mamba_ssm", "causal_conv1d"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:                        # not installed, or no __version__: record and carry on
            info[mod] = None
    try:
        info["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                            text=True, timeout=120).stdout.splitlines()
    except Exception as e:                       # logging must never break a finished run
        info["pip_freeze_error"] = repr(e)
    return info
