"""Float vs. double: how much image error does single precision add?

Renders the same scenes with the normal (double) renderer and a float build,
then compares them pixel by pixel. Same metric as scripts/summarize_bench.py:
a pixel "differs" if any channel is off by more than 2.5/255.

Build both first, from the repo root:
  cmake -S . -B build       -DBH_FLOAT=OFF && cmake --build build -j
  cmake -S . -B build-float -DBH_FLOAT=ON  && cmake --build build-float -j

Then:  analysis/.venv/bin/python analysis/precision.py

Outputs:
  analysis/results/precision.md        table of results
  images/precision_diff.png            where float and double disagree
"""

import csv
import os
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = {"double": os.path.join(ROOT, "build", "blackhole"),
       "float": os.path.join(ROOT, "build-float", "blackhole")}
OUT = os.path.join(ROOT, "analysis", "results", "precision")
COMMON = ["--sky", "checker", "--spp", "1", "--pos", "0,-20,2", "--disk", "none",
          "--res", "640x360"]
TOL = 2.5 / 255


def render(prec, name, extra, csv_path):
    path = os.path.join(OUT, f"{prec}_{name}.png")
    subprocess.run([BIN[prec], *COMMON, *extra, "-o", path, "--csv", csv_path],
                   check=True, capture_output=True)
    return path


def load(path):
    return mpimg.imread(path)[..., :3]


def differ(a, b):
    """Boolean mask of pixels that differ."""
    return (np.abs(a - b) > TOL).any(axis=2)


def main():
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp()
    csv_path = os.path.join(tmp, "runs.csv")

    # 1. Sanity check: the double build after the Real refactor must reproduce
    #    the existing milestone render exactly.
    old = os.path.join(ROOT, "results", "accuracy", "adaptive_0.02.png")
    new = render("double", "check", ["--step", "0.02"], csv_path)
    sanity = differ(load(old), load(new)).mean() * 100
    print(f"Sanity check, double build vs. milestone render: {sanity:.4f}% pixels differ")

    # 2. Reference: double precision, very fine steps (same as milestone ref).
    ref = load(render("double", "ref", ["--step", "0.002"], csv_path))

    settings = [("adaptive 0.02 (default)", "a002", ["--step", "0.02"]),
                ("adaptive 0.005", "a0005", ["--step", "0.005"]),
                ("adaptive 0.002", "a0002", ["--step", "0.002"]),
                ("fixed 0.03", "f003", ["--fixed", "0.03"])]
    rows = []
    masks = {}
    for label, name, extra in settings:
        imgs, times = {}, {}
        for prec in ("double", "float"):
            imgs[prec] = load(render(prec, name, extra, csv_path))
            with open(csv_path) as fh:
                last = list(csv.DictReader(fh))[-1]
            times[prec] = float(last["render_s"])
        fd = differ(imgs["float"], imgs["double"])
        masks[name] = (imgs["double"], imgs["float"], fd)
        rows.append({
            "setting": label,
            "float_vs_double": fd.mean() * 100,
            "double_vs_ref": differ(imgs["double"], ref).mean() * 100,
            "float_vs_ref": differ(imgs["float"], ref).mean() * 100,
            "t_double": times["double"],
            "t_float": times["float"],
        })
        print(f"{label:24s} float vs double {rows[-1]['float_vs_double']:.4f}%   "
              f"double vs ref {rows[-1]['double_vs_ref']:.4f}%   "
              f"float vs ref {rows[-1]['float_vs_ref']:.4f}%   "
              f"time {times['double']:.2f}s / {times['float']:.2f}s")

    # Table.
    lines = [
        "Float vs. double ray math (640x360, checker sky, camera at r = 20, 1 spp).",
        "A pixel differs if any channel is off by more than 2.5/255. Reference: double, adaptive 0.002.",
        f"Sanity check: double build after the change vs. the milestone render: {sanity:.4f}% differ.",
        "",
        "| Step setting | Float vs. double | Double vs. reference | Float vs. reference | CPU time double / float (s) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['setting']} | {r['float_vs_double']:.3f}% | {r['double_vs_ref']:.3f}% | "
                     f"{r['float_vs_ref']:.3f}% | {r['t_double']:.2f} / {r['t_float']:.2f} |")
    with open(os.path.join(ROOT, "analysis", "results", "precision.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # Picture: double, float, and where they differ, at the default setting.
    dbl, flt, fd = masks["a002"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.2))
    axes[0].imshow(dbl)
    axes[0].set_title("double (current renderer)")
    axes[1].imshow(flt)
    axes[1].set_title("float")
    # Dimmed grayscale (the checker sky has its own red lines), with each
    # differing pixel circled, since single pixels are invisible at this size.
    gray = dbl.mean(axis=2) * 0.35
    axes[2].imshow(gray, cmap="gray", vmin=0, vmax=1)
    ys, xs = np.nonzero(fd)
    axes[2].scatter(xs, ys, s=160, facecolors="none", edgecolors="#ffd166",
                    linewidths=2)
    axes[2].set_title(f"pixels that differ (circled): {fd.sum()} of {fd.size:,}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Float vs. double ray math, default adaptive step 0.02", fontsize=13)
    fig.tight_layout()
    path = os.path.join(ROOT, "images", "precision_diff.png")
    fig.savefig(path, dpi=120)
    print("Wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
