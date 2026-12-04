"""
Where our system sits among cursor-control options: information rate vs how invasive / obtrusive.

    python final_presentation/scripts/literature.py

Literature values (bits/s), with their metric. Fitts throughput (ISO 9241-9) is the standard for
pointing devices and the metric of our own number; the BCI numbers are achieved bitrates on typing /
grid tasks, a different metric, drawn hollow. Check each against its source before the talk.
Our value: median Fitts throughput of the 8-target closed-loop runs (results/closed_loop_summary.json).

Writes figures/landscape (with us) and figures/landscape_no_us (for the existing-work slide),
results/literature.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

LIT = [
    {"name": "Mouse", "x": 0, "lo": 3.7, "hi": 4.9, "metric": "fitts",
     "source": "Soukoreff & MacKenzie 2004 (ISO 9241-9 mouse studies ~3.7-4.9); Zhang & MacKenzie 2007: 4.68",
     "url": "https://www.yorku.ca/mack/ijhcs2004.html"},
    {"name": "Eye gaze", "x": 1, "lo": 2.13, "hi": 3.78, "metric": "fitts",
     "source": "Zhang & MacKenzie 2007 (best technique 3.78); Hansen et al. 2018 (HMD gaze 2.13)",
     "url": "https://www.yorku.ca/mack/hcii2007.html"},
    {"name": "Head pointer", "x": 1, "lo": 2.47, "hi": 2.47, "metric": "fitts",
     "source": "Hansen et al. 2018, ETRA (head pointing 2.47)", "url": "https://www.yorku.ca/mack/etra2018.html"},
    {"name": "Tongue Drive\n(magnet)", "x": 3, "lo": 1.67, "hi": 1.67, "metric": "fitts",
     "source": "Yousefi, Huo & Ghovanloo, center-out Fitts task (TDS 1.67, mouse 3.99)",
     "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3168682"},
    {"name": "BrainGate", "x": 4, "lo": 1.4, "hi": 3.7, "metric": "bitrate",
     "source": "Pandarinath et al. 2017 eLife, typing (1.4-3.7 bits/s)", "url": "https://elifesciences.org/articles/18554"},
    {"name": "Neuralink", "x": 4, "lo": 8.0, "hi": 11.3, "metric": "bitrate",
     "source": "Neuralink Webgrid, company-reported (8 BPS 2024; 11.32 BPS Oct 2026)",
     "url": "https://neuralink.com/webgrid"},
]
XCATS = ["Hand\n(reference)", "Camera /\nhead-worn", "Ear + neck\nwearable", "Tongue\npiercing", "Brain\nimplant"]


def figure(withUs: bool, ours: dict) -> None:
    import matplotlib.pyplot as plt

    S.setup(16)
    fig, ax = plt.subplots(figsize=(11.5, 6))
    off = {"Eye gaze": -0.13, "Head pointer": 0.13, "BrainGate": -0.13, "Neuralink": 0.13}
    for r in LIT:
        x = r["x"] + off.get(r["name"], 0)
        hollow = r["metric"] != "fitts"
        col = S.INK2
        if r["hi"] > r["lo"]:
            ax.plot([x, x], [r["lo"], r["hi"]], color=col, lw=5, alpha=0.35, solid_capstyle="round")
        mid = (r["lo"] * r["hi"]) ** 0.5
        ax.plot(x, mid, "o", ms=13, color="white" if hollow else col, mec=col, mew=2.2, zorder=3)
        if r["name"] == "Eye gaze":
            ax.text(x - 0.12, mid, r["name"], ha="right", va="center", fontsize=13.5, color=S.INK)
        else:
            ax.text(x + 0.12, mid, r["name"], va="center", fontsize=13.5, color=S.INK)
    if withUs:
        lo, hi = ours["lo"], ours["hi"]
        ax.plot([2, 2], [lo, hi], color=S.BLUE, lw=6, alpha=0.35, solid_capstyle="round")
        ax.plot(2, ours["mid"], "o", ms=17, color=S.BLUE, mec="white", mew=2, zorder=4)
        ax.text(2.13, ours["mid"], f"This work\n{ours['mid']:.1f} bits/s", va="center", fontsize=15, color=S.INK,
                fontweight="bold")
    else:
        ax.text(2, 1.2, "?", ha="center", va="center", fontsize=40, color=S.BLUE, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 20)
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_ylabel("Information rate (bits/s, log scale)")
    ax.set_xticks(range(len(XCATS)), XCATS, fontsize=14)
    ax.set_xlim(-0.4, 4.9)
    ax.set_xlabel("More invasive / obtrusive →", fontsize=15)
    S.ygrid(ax)
    from matplotlib.lines import Line2D

    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=11, color=S.INK2, label="Fitts throughput (ISO 9241-9)"),
                       Line2D([], [], marker="o", ls="", ms=11, color="white", mec=S.INK2, mew=2,
                              label="BCI bitrate (typing / grid task)")],
              loc="upper left", fontsize=13)
    S.save(fig, "landscape" if withUs else "landscape_no_us")


def main() -> None:
    cl = json.loads((S.RES / "closed_loop_summary.json").read_text())
    import csv

    rows = [r for r in csv.DictReader(open(S.RES / "closed_loop_runs.csv")) if r["status"] == "finished"]
    tp = sorted(float(r["fitts_bps_median"]) for r in rows)
    ours = {"mid": cl["fitts_bps_median_over_finished_runs"], "lo": tp[0], "hi": tp[-1],
            "definition": "median over finished 8-target closed-loop runs of each run's median per-target Fitts "
                          "throughput, log2(D/W+1)/reach time, D = 0.7, W = 0.24"}
    (S.RES / "literature.json").write_text(json.dumps({"ours": ours, "literature": LIT}, indent=1), encoding="utf-8")
    figure(True, ours)
    figure(False, ours)


if __name__ == "__main__":
    main()
