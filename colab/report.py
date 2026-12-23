"""Print the macro-F1 (%) of every finished run of second_centre_colab.ipynb, one short line per run.

python colab/report.py [folder]      (default: MyDrive/MicroPathMamba/second_centre)
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_second_centre import STRICT, score  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/MicroPathMamba/second_centre")
SHORT = {"micropathmamba": "stu", "micropathmamba_cnn": "cnn", "efficientnet_lite0": "eff", "mobilenetv4_s": "mv4", "repvit_m0_9": "rep"}
for d in ("stanford/resize", "stanford/scale", "tcga/resize", "occlusion/occ00", "occlusion/occ25", "occlusion/occ50"):
    print(d)
    table = {}
    for f in sorted((root / d).glob("*_f?_s?.npz")):
        z = np.load(f)
        p, y = z["probs"], z["labels"]
        v = f1_score(y, p.argmax(1), average="macro") if d[0] == "o" else score(p, y.astype(str), STRICT)["macro_f1"]
        table.setdefault(f.stem[-5:], {})[SHORT.get(f.stem[:-6], f.stem[:-6])] = f"{100 * v:.3f}"
    for r, t in table.items():
        print(r, *(f"{k}={v}" for k, v in sorted(t.items(), reverse=True)))
