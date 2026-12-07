"""Animated version of the float vs. double U-curve, for slides.

One panel (b = 3): the double and float lines draw in from big steps to tiny
steps, then the labels appear and it holds. Uses the same experiment as
float_ucurve.py.

Run from the repo root:  analysis/.venv/bin/python analysis/float_ucurve_gif.py
Output: images/float_ucurve.gif
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from float_ucurve import DTYPES, STEPS, STYLE, deflection  # noqa: E402
from integrators import ROOT, deflection_exact  # noqa: E402

B = 3.0
FPS = 8
HOLD_S = 4


def main():
    exact = deflection_exact(B)
    errs = {}
    for name, T in DTYPES.items():
        e = [abs(deflection(B, float(h), T) - exact) for h in STEPS]
        errs[name] = np.maximum(np.array(e), 1e-17)

    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=110)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(STEPS[0] * 1.6, STEPS[-1] / 1.6)  # inverted: smaller steps to the right
    ax.set_ylim(1e-16, 1)
    ax.set_xlabel("step size   (smaller →)", fontsize=12)
    ax.set_ylabel("error in the ray's bend (rad)", fontsize=12)
    ax.set_title("Float vs. double: smaller steps stop helping float", fontsize=14)
    ax.grid(True, which="major", alpha=0.3)
    ax.axvspan(0.015, 0.03, color="#999999", alpha=0.18, lw=0)

    lines = {name: ax.plot([], [], label=name, ms=6, lw=2, **STYLE[name])[0]
             for name in DTYPES}
    ax.legend(loc="lower left", fontsize=11)

    trough = (STEPS <= 0.03) & (STEPS >= 0.001)
    floor = float(np.median(errs["float (float32)"][trough]))
    extras = [
        ax.text(0.021, 0.3, "≈ our\nrenderer's step", ha="center", va="top",
                fontsize=9, color="#555555"),
        ax.text(0.09, 0.97, "big steps:\nmethod error", transform=ax.transAxes,
                va="top", fontsize=10, color="#444444"),
        ax.text(0.96, 0.52, "tiny steps:\nfloat's rounding\nerror piles up",
                transform=ax.transAxes, va="top", ha="right", fontsize=10,
                color=STYLE["float (float32)"]["color"]),
        ax.text(5.5e-3, floor / 25, f"float levels off at ~{floor:.0e}", fontsize=10,
                color=STYLE["float (float32)"]["color"], ha="center", va="top"),
    ]
    for t in extras:
        t.set_visible(False)

    n = len(STEPS)

    def update(i):
        k = min(i + 1, n)
        for name, ln in lines.items():
            ln.set_data(STEPS[:k], errs[name][:k])
        for t in extras:
            t.set_visible(i >= n)
        return list(lines.values()) + extras

    anim = FuncAnimation(fig, update, frames=n + FPS * HOLD_S, blit=False)
    out = os.path.join(ROOT, "images", "float_ucurve.gif")
    anim.save(out, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print("Wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
