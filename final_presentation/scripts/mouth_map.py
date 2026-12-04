"""
How tongue movements map to cursor directions (subject0): the mouth seen from above, lips at the top, next
to the 8-target screen. Tongue out / forward = up, back toward the throat = down, into the left / right cheek
= left / right; diagonals are in between. Seen from above with the face toward the top of the page, the
user's right is on the right, as on the screen.

    python final_presentation/scripts/mouth_map.py

Writes figures/mouth_map.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

DIRS = {  # name: (unit vector, colour, mouth label)
    "up": ((0, 1), S.BLUE, "tongue out (past the lips)"),
    "down": ((0, -1), S.ORANGE, "back toward\nthe throat"),
    "left": ((-1, 0), S.AQUA, "left\ncheek"),
    "right": ((1, 0), S.MAGENTA, "right\ncheek"),
}


def arrow(ax, x0, y0, x1, y1, col, lw=3.2, ls="-", head=14):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"-|>,head_length={head / 20},head_width={head / 30}",
                                 color=col, lw=lw, ls=ls, mutation_scale=20, zorder=5, shrinkA=0, shrinkB=0))


def mouth(ax) -> None:
    from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch
    from matplotlib.path import Path as MPath

    ink, soft = "#3b3a37", "#d9d7d0"
    # head outline (face toward the top)
    ax.add_patch(Ellipse((0, -0.05), 2.35, 2.75, fc="#f6f4ef", ec=soft, lw=2, zorder=0))
    # dental arch: a U of small teeth, open toward the throat
    th = np.linspace(np.radians(200), np.radians(-20), 16)
    for t in th:
        x, y = 0.62 * np.cos(t), 0.30 + 0.62 * np.sin(t) * 0.95
        ax.add_patch(Ellipse((x, y), 0.15, 0.12, angle=np.degrees(t) + 90, fc="white", ec=ink, lw=1.1, zorder=2))
    # tongue: a rounded body inside the arch, tip toward the lips
    verts = [(0, 0.62), (0.34, 0.6), (0.44, 0.1), (0.40, -0.55), (0.0, -0.62), (-0.40, -0.55), (-0.44, 0.1),
             (-0.34, 0.6), (0, 0.62)]
    codes = [MPath.MOVETO] + [MPath.CURVE4] * 3 + [MPath.CURVE4] * 3 + [MPath.CURVE4] * 2
    codes = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3,
             MPath.CURVE3, MPath.CURVE3]
    ax.add_patch(PathPatch(MPath(verts, codes), fc="#f2b8b5", ec="#c97f7b", lw=1.6, zorder=3))
    ax.plot([0, 0], [-0.45, 0.42], color="#c97f7b", lw=1, zorder=3)  # midline groove
    # lips at the top
    ax.add_patch(FancyBboxPatch((-0.32, 1.02), 0.64, 0.09, boxstyle="round,pad=0.03", fc="#e39a95", ec="#c97f7b",
                                lw=1.2, zorder=2))


def main() -> None:
    import matplotlib.pyplot as plt

    S.setup(15)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.25})
    for ax in (a, b):
        ax.set_aspect("equal")
        ax.set_axis_off()

    # ---- mouth, from above
    mouth(a)
    tip = (0.0, 0.25)
    reach = {"up": 0.95, "down": 0.95, "left": 0.85, "right": 0.85}
    labelAt = {"up": (0, 1.16), "down": (0, -0.88), "left": (-1.05, 0.25), "right": (1.05, 0.25)}
    for k, ((ux, uy), col, lab) in DIRS.items():
        arrow(a, tip[0], tip[1], tip[0] + ux * reach[k], tip[1] + uy * reach[k], col)
    a.plot(*tip, "o", ms=9, color=S.INK, zorder=6)
    for k, (x, y) in labelAt.items():
        col, lab = DIRS[k][1], DIRS[k][2]
        ha = {"left": "right", "right": "left"}.get(k, "center")
        va = {"up": "bottom", "down": "top"}.get(k, "center")
        dx = {"left": -0.06, "right": 0.06}.get(k, 0)
        dy = {"up": 0.06, "down": -0.04}.get(k, 0)
        a.text(x + dx, y + dy, lab, ha=ha, va=va, fontsize=15, color=col, fontweight="bold", zorder=7,
               bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.85))
    a.set_xlim(-1.75, 1.75)
    a.set_ylim(-1.55, 1.5)


    # ---- screen: 8 targets as in the prompter
    from matplotlib.patches import Circle, FancyBboxPatch

    b.add_patch(FancyBboxPatch((-1.12, -1.12), 2.24, 2.24, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white",
                               ec="#bebec4", lw=2.5))
    R = 0.7
    for k in range(8):
        ang = 2 * np.pi * k / 8
        diag = k % 2 == 1
        b.add_patch(Circle((R * np.cos(ang), R * np.sin(ang)), 0.12, fc="none", ec="#96969e", lw=1.6))
        if diag:
            arrow(b, 0.13 * np.cos(ang), 0.13 * np.sin(ang), (R - 0.15) * np.cos(ang), (R - 0.15) * np.sin(ang),
                  "#c4c3bd", lw=1.8, head=9)
    for k, ((ux, uy), col, _) in DIRS.items():
        arrow(b, 0.13 * ux, 0.13 * uy, (R - 0.15) * ux, (R - 0.15) * uy, col)
    b.add_patch(Circle((0, 0), 0.06, fc="#00c4ec", ec="none", zorder=6))
    b.add_patch(Circle((0, 0), 0.096, fc="none", ec="#46464e", lw=1.6, zorder=6))
    b.text(0, -1.25, "diagonals: in between (e.g. out + right = up-right)", ha="center", va="top", fontsize=13,
           color=S.INK2)
    b.set_xlim(-1.4, 1.4)
    b.set_ylim(-1.55, 1.4)


    # ---- link
    fig.text(0.29, 0.84, "Tongue (mouth seen from above)", ha="center", fontsize=17)
    fig.text(0.72, 0.84, "Cursor (screen)", ha="center", fontsize=17)
    fig.text(0.5, 0.5, "→", ha="center", va="center", fontsize=44, color=S.INK2)
    S.save(fig, "mouth_map")


if __name__ == "__main__":
    main()
