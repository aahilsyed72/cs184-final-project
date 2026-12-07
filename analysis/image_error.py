"""Image error vs. render time, for the milestone accuracy renders.

Uses the renders and timings that scripts/bench.sh already produced in
results/accuracy/ and results/accuracy.csv (640x360, checker sky, 8 threads),
compares each against results/accuracy/ref.png (adaptive step 0.002), and plots
error against render time, one line for adaptive steps and one for fixed.

Two error measures:
  % of pixels that differ by more than 2.5/255 (same as the milestone table)
  RMSE over all pixels and channels, in 0-255 units

Run from the repo root:  analysis/.venv/bin/python analysis/image_error.py
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACC = os.path.join(ROOT, "results", "accuracy")
COLORS = {"adaptive": "#3c9d5d", "fixed": "#d1495b"}


def main():
    ref = mpimg.imread(os.path.join(ACC, "ref.png"))[..., :3]
    rows = []
    with open(os.path.join(ROOT, "results", "accuracy.csv")) as fh:
        for r in csv.DictReader(fh):
            mode, p = r["step_mode"], r["step_param"]
            if mode == "adaptive" and float(p) == 0.002:
                continue  # the reference itself
            img = mpimg.imread(os.path.join(ACC, f"{mode}_{p}.png"))[..., :3]
            d = img - ref
            rows.append({
                "mode": mode, "param": p, "time": float(r["render_s"]),
                "steps": float(r["mean_steps_per_ray"]),
                "pct": (np.abs(d) > 2.5 / 255).any(axis=2).mean() * 100,
                "rmse": np.sqrt((d ** 2).mean()) * 255,
            })

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, key, label in ((axes[0], "pct", "% of pixels differing from reference"),
                           (axes[1], "rmse", "RMSE vs. reference (0–255 scale)")):
        for mode in ("adaptive", "fixed"):
            # Zero error can't sit on a log axis: draw it at the floor and say so.
            pts = sorted((r["time"], max(r[key], 1e-4),
                          r["param"] + (" (error 0)" if r[key] == 0 else ""))
                         for r in rows if r["mode"] == mode)
            t, e, p = zip(*pts)
            ax.loglog(t, e, "o-", color=COLORS[mode], label=f"{mode} steps", ms=6)
            for ti, ei, pi in zip(t, e, p):
                ax.annotate(pi, (ti, ei), textcoords="offset points", xytext=(6, 4),
                            fontsize=8, color=COLORS[mode])
        ax.set_xlabel("render time (s), 640×360, 8 threads")
        ax.set_ylabel(label)
        ax.grid(True, which="major", alpha=0.3)
    axes[0].legend()
    fig.suptitle("Image error vs. render time  (labels = step setting; "
                 "reference = adaptive 0.002)", fontsize=12)
    fig.tight_layout()
    out = os.path.join(ROOT, "images", "image_error.png")
    fig.savefig(out, dpi=150)

    lines = ["| Step setting | Mean steps/ray | Render time (s) | Pixels differing | RMSE (0–255) |",
             "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["mode"], r["time"])):
        lines.append(f"| {r['mode']} {r['param']} | {r['steps']:.0f} | {r['time']:.3f} | "
                     f"{r['pct']:.3f}% | {r['rmse']:.2f} |")
    with open(os.path.join(ROOT, "analysis", "results", "image_error.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
