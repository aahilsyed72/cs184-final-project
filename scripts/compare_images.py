#!/usr/bin/env python3
"""Compare renders against a reference image.

usage: scripts/compare_images.py REF.png IMG.png [IMG2.png ...] [--diff-dir DIR] [--gain 20]

For each image prints:
  differ_pct  % of pixels where any channel is off by more than 2/255
              (same metric as scripts/summarize_bench.py)
  rmse        root-mean-square error over all channels, in 8-bit units
  max         largest single-channel difference, in 8-bit units
With --diff-dir, also writes an amplified |IMG - REF| image for each one.
"""
import argparse
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np


def load(p):
    return mpimg.imread(p)[..., :3].astype(np.float64)


def metrics(ref, img):
    d = np.abs(img - ref)
    return {
        "differ_pct": float((d > 2.5 / 255).any(axis=2).mean() * 100),
        "rmse": float(np.sqrt((d ** 2).mean()) * 255),
        "max": float(d.max() * 255),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("imgs", nargs="+")
    ap.add_argument("--diff-dir")
    ap.add_argument("--gain", type=float, default=20.0)
    a = ap.parse_args()
    ref = load(a.ref)
    print(f"{'image':40s} {'differ_pct':>10s} {'rmse':>8s} {'max':>6s}")
    for p in a.imgs:
        img = load(p)
        m = metrics(ref, img)
        print(f"{Path(p).name:40s} {m['differ_pct']:10.4f} {m['rmse']:8.3f} {m['max']:6.0f}")
        if a.diff_dir:
            Path(a.diff_dir).mkdir(parents=True, exist_ok=True)
            d = np.clip(np.abs(img - ref) * a.gain, 0, 1)
            mpimg.imsave(Path(a.diff_dir) / f"{Path(p).stem}_diff.png", d)


if __name__ == "__main__":
    main()
