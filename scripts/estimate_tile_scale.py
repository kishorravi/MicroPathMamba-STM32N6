"""Estimate the pixel size of tiles without metadata from the size of lymphocyte nuclei.

python scripts/estimate_tile_scale.py --dl <tiles> --out provenance/second_centre
Lymphoid tiles of a set with a known pixel size (Stanford 0.25 um, CRC-VAL-HE-7K 0.5 um) calibrate the measure. The nuclear
diameter in pixels of the TCGA tiles then gives their pixel size, if lymphocyte nuclei are equally large in both sets.
Also tests for the 8-pixel JPEG grid of the original slide, which survives only if the tile was not resampled.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import regionprops
from skimage.segmentation import watershed

SETS = {"crc7k": ("crc7k/CRC-VAL-HE-7K/LYM", 0.5), "stanford": ("starc/STANFORD-CRC-HE-VAL-SMALL/LYM", 0.25),
        "tcga": ("tcga/STANFORD-TCGA-CRC-HE-20K-NORMALIZED/LYM", None)}


def nuclei(im, up):
    """Median equivalent diameter (input pixels) of separated nuclei; up brings coarse images to a workable size."""
    im = im.resize((im.width * up, im.height * up), Image.BICUBIC)
    h = gaussian(rgb2hed(np.asarray(im))[..., 0], 1)
    mask = ndi.binary_opening(h > threshold_otsu(h), iterations=2)
    dist = gaussian(ndi.distance_transform_edt(mask), 1)
    pk = peak_local_max(dist, min_distance=4, labels=ndi.label(mask)[0], exclude_border=False)
    mk = np.zeros(mask.shape, int)
    mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = watershed(-dist, mk, mask=mask)
    d = [r.equivalent_diameter_area for r in regionprops(lab) if r.solidity > 0.9 and r.area > 30
         and r.bbox[0] > 0 and r.bbox[1] > 0 and r.bbox[2] < lab.shape[0] and r.bbox[3] < lab.shape[1]]
    return (np.median(d) / up if len(d) >= 5 else np.nan), len(d)


def grid(im):
    """Strength of the 8-pixel block grid: mean step across the strongest phase over the mean of the other phases."""
    g = np.asarray(im, float).mean(2)
    e = np.abs(2 * g[:, 1:-2] - g[:, :-3] - 2 * g[:, 2:-1] + g[:, 3:]).mean(0)
    p = np.array([e[i::8].mean() for i in range(8)])
    return p.max() / np.median(p)


def one(args):
    f, up = args
    im = Image.open(f).convert("RGB")
    return (*nuclei(im, up), grid(im))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    rng, rows = np.random.default_rng(0), []
    jobs = {}
    for s, (d, mpp) in SETS.items():
        files = sorted((a.dl / d).iterdir())
        jobs[s] = ([files[i] for i in np.sort(rng.choice(len(files), a.n, replace=False))], mpp)
    with ProcessPoolExecutor(2) as ex:
        for s, (files, mpp) in jobs.items():
            for f, (d, n, g) in zip(files, ex.map(one, ((f, 2 if s == "crc7k" else 1) for f in files), chunksize=20)):
                rows.append({"set": s, "file": f.name, "diameter_px": d, "nuclei": n, "grid8": g, "um_per_px": mpp})
    t = pd.DataFrame(rows)
    t["diameter_um"] = t.diameter_px * t.um_per_px
    t.to_csv(a.out / "tile_scale_estimate.csv", index=False, float_format="%.3f")
    print(t.groupby("set")[["diameter_px", "diameter_um", "nuclei", "grid8"]].describe(percentiles=[.05, .25, .5, .75, .95]).T.round(2).to_string())
    ref = t[t.set == "stanford"].diameter_px.median() * 0.25
    q = t[t.set == "tcga"].diameter_px
    print("estimated TCGA um/px", round(ref / q.median(), 3), "per tile 5-95%", (ref / q.quantile([.95, .05])).round(3).tolist())


if __name__ == "__main__":
    main()
