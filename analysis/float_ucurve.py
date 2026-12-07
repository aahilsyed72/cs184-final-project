"""Float vs. double: the U-curve of truncation vs. round-off error.

Traces one ray with RK4 (the renderer's method) at many step sizes, once with
all ray math in float32 and once in float64, and compares the deflection angle
to the exact value from integrators.deflection_exact.

  big steps   -> error from the method itself (truncation), same for both types
  small steps -> float32's rounding error piles up over many steps, so float's
                 error turns around and grows: the bottom of its "U" is the
                 best step size float can do

Only u and w (position and direction) are stored in the chosen type. The angle
phi is computed as n*h in double, because the renderer has no phi variable to
round; its round-off comes from updating position and direction, as here.

Run from the repo root:  analysis/.venv/bin/python analysis/float_ucurve.py
Outputs: images/float_ucurve.png, analysis/results/float_ucurve.md
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from integrators import ROOT, deflection_exact  # noqa: E402

B_VALUES = [3.0, 2.65]
STEPS = np.logspace(0.0, -5.0, 21)   # step size h in radians
DTYPES = {"double (float64)": np.float64, "float (float32)": np.float32}
STYLE = {"double (float64)": dict(color="#2e86ab", marker="o"),
         "float (float32)": dict(color="#e07a1f", marker="s")}


def rk4(u, w, h, T):
    """One RK4 step done entirely in type T."""
    def f(u, w):
        return w, T(-1) * u + T(1.5) * u * u
    half = T(0.5) * h
    a1, b1 = f(u, w)
    a2, b2 = f(u + half * a1, w + half * b1)
    a3, b3 = f(u + half * a2, w + half * b2)
    a4, b4 = f(u + h * a3, w + h * b3)
    sixth = h / T(6)
    return (u + sixth * (a1 + T(2) * a2 + T(2) * a3 + a4),
            w + sixth * (b1 + T(2) * b2 + T(2) * b3 + b4))


def deflection(b, h, T):
    """Deflection angle, or None if the ray is (wrongly) captured."""
    h_t = T(h)
    u, w = T(0), T(1.0 / b)
    n = 0
    while n * h < 200.0:
        u2, w2 = rk4(u, w, h_t, T)
        if u2 < 0:
            # Exact exit inside this last step: Newton on the step size, same type.
            s = h_t * u / (u - u2)
            for _ in range(3):
                us, ws = rk4(u, w, s, T)
                s = s - us / ws
            return n * h + float(s) - math.pi
        if u2 >= 1:
            return None
        u, w, n = u2, w2, n + 1
    return None


def main():
    lines = ["| b | Type | Best step h | Smallest error (rad) |", "|---|---|---|---|"]
    fig, axes = plt.subplots(1, len(B_VALUES), figsize=(13, 4.8), sharey=True)
    for ax, b in zip(axes, B_VALUES):
        exact = deflection_exact(b)
        for name, T in DTYPES.items():
            errs = []
            for h in STEPS:
                d = deflection(b, float(h), T)
                errs.append(abs(d - exact) if d is not None else np.nan)
            errs = np.maximum(np.array(errs), 1e-17)
            ax.loglog(STEPS, errs, label=name, ms=5, lw=1.6, **STYLE[name])
            i = int(np.nanargmin(errs))
            lines.append(f"| {b:g} | {name} | {STEPS[i]:.1e} | {errs[i]:.1e} |")
            print(f"b = {b:g}  {name:17s} best h = {STEPS[i]:.1e}  error = {errs[i]:.1e}")
            if T is np.float32:
                # Float's floor: its typical error in the trough of the U
                # (0.001 <= h <= 0.03). Single minima are lucky cancellations,
                # so the median is the honest number.
                trough = (STEPS <= 0.03) & (STEPS >= 0.001)
                floor = float(np.nanmedian(errs[trough]))
                ax.hlines(floor, 0.03, 0.001, color=STYLE[name]["color"], ls=":", lw=1.5)
                ax.text(5.5e-3, floor / 25, f"float levels off at ~{floor:.0e}",
                        fontsize=9, color=STYLE[name]["color"], ha="center", va="top")
                lines.append(f"| {b:g} | float, typical in trough (0.001 ≤ h ≤ 0.03) | – | {floor:.1e} |")
        # Roughly the renderer's angular step near the hole (adaptive 0.02 * r).
        ax.axvspan(0.015, 0.03, color="#999999", alpha=0.18, lw=0)
        ax.text(0.021, 0.3, "≈ renderer's\nstep", ha="center", va="top", fontsize=8,
                color="#555555")
        ax.invert_xaxis()
        ax.set_title(f"RK4, b = {b:g}  (deflection {exact:.2f} rad)", fontsize=11)
        ax.set_xlabel("step size h   (smaller →)")
        ax.grid(True, which="major", alpha=0.3)
        ax.text(0.03, 0.95, "big steps:\nmethod error", transform=ax.transAxes,
                va="top", fontsize=9, color="#444444")
        ax.text(0.97, 0.95, "tiny steps:\nrounding error piles up", transform=ax.transAxes,
                va="top", ha="right", fontsize=9, color="#444444")
    axes[0].set_ylabel("|deflection error| (rad)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Float vs. double: smaller steps stop helping float", fontsize=13)
    fig.tight_layout()
    out = os.path.join(ROOT, "images", "float_ucurve.png")
    fig.savefig(out, dpi=150)
    with open(os.path.join(ROOT, "analysis", "results", "float_ucurve.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("Wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
