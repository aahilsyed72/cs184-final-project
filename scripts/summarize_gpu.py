#!/usr/bin/env python3
"""Summarize results/gpu/bench.csv (written by scripts/bench_gpu.sh).

Scores every render against the reference (CPU, double, adaptive step 0.002) and writes:
  results/gpu/summary.md          speedup table + optimization tables (markdown)
  results/gpu/accuracy.csv        per-run time and image error
  images/gpu_frame_time_vs_error.png
  images/gpu_speedup.png
  images/gpu_diff_mega.png, images/gpu_diff_lut.png   (|GPU - reference| x 20)
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent.parent
gdir = root / "results" / "gpu"
img_dir = root / "images"
rows = list(csv.DictReader(open(gdir / "bench.csv")))
for r in rows:
    r["name"] = Path(r["image"]).stem
by = {r["name"]: r for r in rows}

ref = mpimg.imread(gdir / "renders" / "ref.png")[..., :3].astype(np.float64)


def score(name):
    img = mpimg.imread(gdir / "renders" / f"{name}.png")[..., :3].astype(np.float64)
    d = np.abs(img - ref)
    return float((d > 2.5 / 255).any(axis=2).mean() * 100), float(np.sqrt((d ** 2).mean()) * 255), d


for r in rows:
    r["differ_pct"], r["rmse"], _ = score(r["name"])
    r["ms"] = float(r["median_s"]) * 1000

with open(gdir / "accuracy.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "backend", "step_mode", "step_param", "median_ms", "min_ms", "gpu_kernel_ms",
                "lut_build_ms", "mean_steps_per_ray", "differ_pct", "rmse_8bit"])
    for r in rows:
        w.writerow([r["name"], r["backend"], r["step_mode"], r["step_param"], f"{r['ms']:.2f}",
                    f"{float(r['min_s']) * 1000:.2f}", f"{float(r['gpu_kernel_s']) * 1000:.2f}",
                    f"{float(r['lut_build_s']) * 1000:.2f}", r["mean_steps_per_ray"],
                    f"{r['differ_pct']:.4f}", f"{r['rmse']:.3f}"])

out = []
ref_ms = by["ref"]["ms"]
cpu1 = by.get("cpu1")
cpu8 = by["cpu8"]
waves = sorted([r for r in rows if r["name"].startswith("gpu_wave_b")], key=lambda r: r["ms"])
best_wave = waves[0]

# ---------------------------------------------------------------- main table
out.append("### Frame time, 1280x720, 1 spp, default camera, star sky + blackbody disk, adaptive step 0.02\n")
out.append("Median of repeated runs after a warm-up. GPU times are wall clock for the whole frame "
           "(dispatch to completion, including the lookup-table build for the table mode). "
           "Error is against a CPU double-precision render with 10x smaller steps (step 0.002).\n")
out.append("| method | frame time (ms) | speedup vs CPU 1 thread | speedup vs CPU 8 threads | "
           "vs GPU float | mean RK4 steps/ray | pixels differing | RMSE (8-bit) |")
out.append("|---|---|---|---|---|---|---|---|")
# The table-reuse row: same table, camera moved but at the same radius (e.g. turning
# or orbiting), so the CPU build is skipped and only upload + kernel remain.
lut_reuse = dict(by["gpu_lut"])
lut_reuse["ms"] = by["gpu_lut"]["ms"] - float(by["gpu_lut"]["lut_build_s"]) * 1000
chain = [("CPU, 1 thread (double)", cpu1), ("CPU, 8 threads OpenMP (double)", cpu8),
         ("GPU, emulated double (df64)", by["gpu_df64"]), ("GPU, float", by["gpu_mega"]),
         (f"GPU, float + wavefront compaction (best budget, {best_wave['name'].split('_b')[1]})", best_wave),
         ("GPU, float + deflection lookup table (rebuilt every frame)", by["gpu_lut"]),
         ("GPU, float + deflection lookup table (reused, same camera radius)", lut_reuse)]
gpu_float_ms = by["gpu_mega"]["ms"]
for label, r in chain:
    if r is None:
        continue
    s1 = f"{float(cpu1['ms']) / r['ms']:.1f}x" if cpu1 else "-"
    s8 = f"{cpu8['ms'] / r['ms']:.1f}x"
    sg = f"{gpu_float_ms / r['ms']:.2f}x" if r["backend"].startswith("gpu") else "-"
    steps = "0 (table)" if r["backend"] == "gpu-lut" else f"{float(r['mean_steps_per_ray']):.0f}"
    out.append(f"| {label} | {r['ms']:.1f} | {s1} | {s8} | {sg} | {steps} | {r['differ_pct']:.4f}% | {r['rmse']:.3f} |")
out.append(f"\nReference render (CPU 8 threads, step 0.002): {ref_ms:.0f} ms.\n")

# ---------------------------------------------------------------- wavefront budget
out.append("### Wavefront: steps per ray per pass\n")
out.append("| budget | frame time (ms) | GPU kernel time (ms) | passes | vs plain GPU float |")
out.append("|---|---|---|---|---|")
for r in sorted(waves, key=lambda r: int(r["name"].split("_b")[1])):
    out.append(f"| {r['name'].split('_b')[1]} | {r['ms']:.1f} | {float(r['gpu_kernel_s']) * 1000:.1f} | "
               f"{r['passes']} | {by['gpu_mega']['ms'] / r['ms']:.2f}x |")

# ---------------------------------------------------------------- adaptive vs fixed
out.append("\n### Adaptive vs. fixed steps (fixed 0.03 = adaptive's step size at the photon sphere)\n")
out.append("| method | adaptive 0.02 (ms) | fixed 0.03 (ms) | fixed / adaptive | mean steps/ray adaptive -> fixed |")
out.append("|---|---|---|---|---|")
for label, a, f in [("CPU 8 threads", "cpu8", "cpu8_fixed0.03"), ("GPU float", "gpu_mega", "gpu_mega_fixed0.03"),
                    ("GPU wavefront (budget 32)", "gpu_wave_b32", "gpu_wave_fixed0.03")]:
    ra, rf = by[a], by[f]
    out.append(f"| {label} | {ra['ms']:.1f} | {rf['ms']:.1f} | {rf['ms'] / ra['ms']:.1f}x | "
               f"{float(ra['mean_steps_per_ray']):.0f} -> {float(rf['mean_steps_per_ray']):.0f} |")

# ---------------------------------------------------------------- precision
out.append("\n### Precision: float vs. emulated double on the GPU (adaptive steps)\n")
out.append("| step | float (ms) | df64 (ms) | df64 / float | float: pixels differing | df64: pixels differing |")
out.append("|---|---|---|---|---|---|")
for s in ["0.005", "0.01", "0.02", "0.05", "0.1"]:
    fn = "gpu_mega" if s == "0.02" else f"gpu_mega_step{s}"
    dn = "gpu_df64" if s == "0.02" else f"gpu_df64_step{s}"
    if fn in by and dn in by:
        a, b = by[fn], by[dn]
        out.append(f"| {s} | {a['ms']:.1f} | {b['ms']:.1f} | {b['ms'] / a['ms']:.1f}x | "
                   f"{a['differ_pct']:.4f}% | {b['differ_pct']:.4f}% |")

# ---------------------------------------------------------------- LUT size
out.append("\n### Lookup table size (launch angles x orbit-angle samples)\n")
out.append("| table | build on CPU (ms) | frame time incl. build (ms) | GPU kernel (ms) | pixels differing | RMSE |")
out.append("|---|---|---|---|---|---|")
luts = [("512x128", "gpu_lut_512x128"), ("1024x256", "gpu_lut_1024x256"), ("2048x512", "gpu_lut_2048x512"),
        ("4096x1024", "gpu_lut"), ("8192x2048", "gpu_lut_8192x2048")]
for label, n in luts:
    if n in by:
        r = by[n]
        out.append(f"| {label} | {float(r['lut_build_s']) * 1000:.1f} | {r['ms']:.1f} | "
                   f"{float(r['gpu_kernel_s']) * 1000:.2f} | {r['differ_pct']:.4f}% | {r['rmse']:.3f} |")

# ---------------------------------------------------------------- SIMD utilization
# Why compaction doesn't pay: a SIMD group (32 lanes) runs until its slowest ray is
# done. Utilization = useful lane-steps / (32 x slowest ray's steps), summed over groups.
hits = gdir / "renders" / "hits.csv"
if hits.exists():
    W, H = 1280, 720
    st = np.loadtxt(hits, delimiter=",", skiprows=1, usecols=5).reshape(H, W)
    def util(bw, bh):
        b = st[: H // bh * bh, : W // bw * bw].reshape(H // bh, bh, W // bw, bw).swapaxes(1, 2)
        b = b.reshape(-1, bw * bh)
        return b.sum() / (b.max(axis=1).sum() * bw * bh) * 100
    out.append("\n### SIMD utilization of the plain GPU kernel (from per-pixel RK4 step counts)\n")
    out.append("Fraction of SIMD lanes doing useful work, if each 32-lane group waits for its slowest ray.\n")
    out.append("| pixels per SIMD group | utilization |")
    out.append("|---|---|")
    out.append(f"| 8x4 block (our 8x8 threadgroups) | {util(8, 4):.1f}% |")
    out.append(f"| 32x1 row segment | {util(32, 1):.1f}% |")
    rnd = np.random.default_rng(0).permutation(st.ravel())[: (st.size // 32) * 32].reshape(-1, 32)
    out.append(f"| 32 random pixels (no locality) | {rnd.sum() / (rnd.max(axis=1).sum() * 32) * 100:.1f}% |")
    out.append(f"\nSteps per ray: mean {st.mean():.0f}, median {np.median(st):.0f}, "
               f"99th percentile {np.percentile(st, 99):.0f}, max {st.max():.0f}.")

text = "\n".join(out) + "\n"
(gdir / "summary.md").write_text(text)
print(text)

# ---------------------------------------------------------------- plots
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555"})
INK = "#333333"
# Validated categorical palette (scripts/validate_palette.js, light mode), fixed order.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

def series(names):
    # Keep the parameter order (step size / table size), not time order.
    return [(by[n]["ms"], by[n]["differ_pct"]) for n in names if n in by]

steps = ["0.2", "0.1", "0.05", "0.02", "0.01", "0.005"]
def sweep(prefix, base):
    return [base if s == "0.02" else f"{prefix}_step{s}" for s in steps]

# (label, runs, marker, label anchor index, label offset in points, horizontal alignment).
# The wavefront line is left out: it lies on top of "GPU float" (see the table).
groups = [
    ("CPU 8 threads (double)", sweep("cpu8", "cpu8"), "o", -1, (10, 0), "left"),
    ("GPU float", sweep("gpu_mega", "gpu_mega"), "s", 4, (0, -15), "center"),
    ("GPU emulated double", sweep("gpu_df64", "gpu_df64"), "D", -1, (-12, 0), "right"),
    ("GPU float, fixed steps", ["gpu_mega_fixed1", "gpu_mega_fixed0.3", "gpu_mega_fixed0.1",
                                "gpu_mega_fixed0.03"], "v", 2, (10, 0), "left"),
    ("GPU lookup table", ["gpu_lut_512x128", "gpu_lut_1024x256", "gpu_lut_2048x512", "gpu_lut",
                          "gpu_lut_8192x2048"], "P", -1, (10, 0), "left"),
]
colors = [C[0], C[1], C[3], C[4], C[5]]  # keep each entity's slot from the fixed order
fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
for (label, names, mk, ai, off, ha), col in zip(groups, colors):
    pts = series(names)
    if not pts:
        continue
    x = [p[0] for p in pts]
    y = [p[1] for p in pts]
    ax.plot(x, y, color=col, lw=2, marker=mk, ms=8, mec="white", mew=1.5, label=label, zorder=3)
    ax.annotate(label, (x[ai], y[ai]), xytext=off, textcoords="offset points", va="center", ha=ha,
                fontsize=9.5, color=INK)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("frame time (ms, log scale)")
ax.set_ylabel("pixels differing from reference (%, log scale)")
ax.set_title("Frame time vs. image error, 1280x720", loc="left", color=INK, fontsize=13)
ax.grid(True, which="major", color="#e6e6e6", lw=0.8, zorder=0)
ax.legend(frameon=False, fontsize=9.5, loc="upper right")
ax.text(0.0, -0.13, "Each line runs from coarse to fine: adaptive step 0.2 -> 0.005 (CPU, GPU float, df64), "
        "fixed step 1 -> 0.03, table 512x128 -> 8192x2048.\nReference: CPU double, adaptive step 0.002. "
        "A pixel differs if any channel is off by more than 2/255.",
        transform=ax.transAxes, fontsize=8.5, color="#666666", va="top")
x0, x1 = ax.get_xlim()
ax.set_xlim(x0, x1 * 4)  # room for direct labels
fig.tight_layout()
fig.savefig(img_dir / "gpu_frame_time_vs_error.png")

# Speedup bars (single series: one color, values labelled on the bars).
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
labels = [l for l, r in chain if r is not None][::-1]
vals = [r["ms"] for l, r in chain if r is not None][::-1]
bars = ax.barh(labels, vals, color=C[0], height=0.6, zorder=3)
ax.set_xscale("log")
ax.set_xlabel("frame time (ms, log scale), lower is better")
ax.set_title("1280x720 frame time by method", loc="left", color=INK, fontsize=13)
base = float(cpu1["ms"]) if cpu1 else cpu8["ms"]
for b, v in zip(bars, vals):
    ax.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:,.1f} ms  ({base / v:,.0f}x)", va="center",
            fontsize=9.5, color=INK)
ax.set_xlim(min(vals) / 2, max(vals) * 8)
ax.grid(True, axis="x", which="major", color="#e6e6e6", lw=0.8, zorder=0)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(img_dir / "gpu_speedup.png")

# Amplified difference images.
for name, outname in [("gpu_mega", "gpu_diff_mega.png"), ("gpu_lut", "gpu_diff_lut.png")]:
    _, _, d = score(name)
    mpimg.imsave(img_dir / outname, np.clip(d * 20, 0, 1))
print("wrote", gdir / "summary.md", "and images/gpu_*.png")
