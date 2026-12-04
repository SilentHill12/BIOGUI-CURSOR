"""
Everyone's results as a figure (plain journal style, like calibration_curve).

    python final_presentation/scripts/everyone_figure.py

Left: offline direction accuracy (within 22.5 deg) per subject, same protocol for everyone
(results/everyone_open_loop.json, everyone.py), bars = mean of 3 seeds, error bars = SD over seeds.
Right: live center-out runs, targets reached per run (dots) and pooled over runs (bars), from the session
files (results_tables.centerOutRuns).

Writes figures/everyone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from results_tables import centerOutRuns  # noqa: E402


def main() -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    ev = json.loads((S.RES / "everyone_open_loop.json").read_text())
    runs0 = centerOutRuns("subject0")
    runs2 = centerOutRuns("subject2")

    mpl.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 14, "axes.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
                         "ytick.right": True, "xtick.major.size": 0, "ytick.major.size": 5,
                         "ytick.minor.visible": True, "ytick.minor.size": 2.5, "ytick.minor.right": True,
                         "svg.fonttype": "none"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.28})
    col = "#1f4e79"

    # ---- offline
    subs = list(ev)
    m = [100 * ev[s]["mean"]["in22"] for s in subs]
    sd = [100 * ev[s]["sd"]["in22"] for s in subs]
    x = np.arange(len(subs))
    a.bar(x, m, 0.6, color=col, yerr=sd, capsize=4, error_kw={"elinewidth": 1.2})
    for i, s in enumerate(subs):
        a.text(i, m[i] + 3, f"{m[i]:.0f}%", ha="center", va="bottom", fontsize=13)
    a.axhline(12.5, color="0.55", lw=1.0, ls=":")
    a.text(1.5, 14, "chance", ha="center", va="bottom", fontsize=11, color="0.4")
    labels = []
    for s in subs:
        r = ev[s]
        task = f"{r['targets']} targets" + ("" if "click_hits" in r["mean"] else ",\nno clench")
        labels.append(f"Subject {s[-1]}\n({task})")
    a.set_xticks(x, labels, fontsize=12.5)
    a.set_ylim(0, 100)
    a.set_xlim(-0.6, len(subs) - 0.4)
    a.set_ylabel("Direction accuracy (%, within ±22.5°)")
    a.set_title("Offline: unseen trials", fontsize=15, loc="left")

    # ---- live
    groups = [("Subject 0\n(8 targets)", [r for r in runs0 if r["targets"] == 8]),
              ("Subject 0\n(4 targets)", [r for r in runs0 if r["targets"] == 4]),
              ("Subject 1", []),
              ("Subject 2\n(4 targets)", runs2)]
    rng = np.random.default_rng(0)
    for i, (lab, rs) in enumerate(groups):
        if not rs:
            b.text(i, 8, "not tested\nlive", ha="center", va="bottom", fontsize=12, color="0.4")
            continue
        hit, n = sum(r["hit"] for r in rs), sum(r["trials"] for r in rs)
        b.bar(i, 100 * hit / n, 0.6, color=col, alpha=0.25, edgecolor=col, lw=1.2)
        per = [100 * r["hit"] / r["trials"] for r in rs if r["trials"]]
        b.scatter(i + rng.uniform(-0.17, 0.17, len(per)), per, s=26, color=col, zorder=3, edgecolor="white", lw=0.6)
        b.text(i, 101.5, f"{hit}/{n}", ha="center", va="bottom", fontsize=12)
    b.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=12.5)
    b.set_ylim(0, 108)
    b.set_yticks(range(0, 101, 20))
    b.set_xlim(-0.6, len(groups) - 0.4)
    b.set_ylabel("Targets reached (%)")
    b.set_title("Live: steering to targets (dots = runs)", fontsize=15, loc="left")

    S.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(S.FIG / f"everyone.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print("wrote figures/everyone.png/.svg")


if __name__ == "__main__":
    main()
