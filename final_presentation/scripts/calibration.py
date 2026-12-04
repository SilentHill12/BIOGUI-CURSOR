"""
How much calibration does a new day need? (subject0)

    python final_presentation/scripts/calibration.py

Base model: models/clench_subject0_2026-11-17_8targets_level_ratios.pt, the deployed CNN (channel
ratios + loudness), trained on 2026-11-17 16:07 and both 2026-11-08 sessions. New days: the two
32-trial 8-direction calibrations, 2026-11-18 18:56 and 2026-11-19 15:45 (4 blocks of 8 trials; every
block contains all 8 directions once).

For each calibration, each block is held out in turn and the model is given n of the other blocks
(n = 0, 1, 2, 3, i.e. 0 / 8 / 16 / 24 trials; every combination, averaged):
- n = 0, as is: yesterday's model, yesterday's input normalization
- n = 1, normalization only: inputs re-standardized on one block, weights untouched
- n >= 1, fine-tuned: the daily recipe of tools/finetune_session.py (re-standardize, then train all
  weights at lr 3e-4 for 300 / n epochs, output scale kept)
Scored on the held-out block: decoded direction within 22.5 / 45 deg of the planned movement on
moving windows, and velocity R^2.

Writes results/calibration_curve.json and figures/calibration_curve.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))
sys.path.insert(0, str(S.REPO / "tools"))

BASE = S.REPO / "models" / "clench_subject0_2026-11-17_8targets_level_ratios.pt"
DAYS = {"Nov 18": "subject0_2026-11-18_18-56-20", "Nov 19": "subject0_2026-11-19_15-45-33"}
EPOCHS_PER_6_BLOCKS, CROP = 50, 128


def scores(Y, P):
    sp = np.hypot(Y[:, 0], Y[:, 1])
    mov = sp > 0.2 * sp.max()
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[mov, 1], P[mov, 0]) -
                                                     np.arctan2(Y[mov, 1], Y[mov, 0]))))))
    r2 = np.mean([1 - np.sum((Y[:, i] - P[:, i]) ** 2) / np.sum((Y[:, i] - Y[:, i].mean()) ** 2) for i in (0, 1)])
    return {"in22": float(np.mean(ang < 22.5)), "in45": float(np.mean(ang < 45)), "r2": float(r2)}


def main() -> None:
    import torch
    from analysis.clench_detect import (clenchSequences, finetuneClenchCnn, inputStats, loadClenchModel,
                                        predictClench)

    torch.set_num_threads(3)
    dev = torch.device("cpu")
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    f = ck["features"]
    shared = f.get("shared_norm", True)
    ymu, ysd = ck["ymu"].numpy()[:, None], ck["ysd"].numpy()[:, None]
    base = loadClenchModel(ck)
    out = {"base_model": BASE.name, "days": {}}
    for day, name in DAYS.items():
        d = clenchSequences(str(S.REPO / "Data" / "aligned" / f"{name}_aligned.npz"), f["drop_channels"],
                            ck["labels"]["lag_ms"], f)
        seqs, blocks = d["seqs"], d["blocks"]
        rows = {"as_is": [], "normalization_only": [], **{f"finetune_{n}": [] for n in (1, 2, 3)}}
        for b in blocks:
            X, Y, M, _ = seqs[b]
            Yt = Y.T[M]
            others = [x for x in blocks if x != b]
            [(v, _)] = predictClench(base, [seqs[b]], ck["mu"].numpy()[:, None], ck["sd"].numpy()[:, None], ymu, ysd)
            rows["as_is"].append(scores(Yt, v))
            for o in others:
                mu, sd = inputStats([seqs[o]], shared)
                [(v, _)] = predictClench(base, [seqs[b]], mu, sd, ymu, ysd)
                rows["normalization_only"].append(scores(Yt, v))
            for n in (1, 2, 3):
                for combo in itertools.combinations(others, n):
                    [(v, _)], _ = finetuneClenchCnn(ck, [seqs[x] for x in combo], [seqs[b]],
                                                    EPOCHS_PER_6_BLOCKS * 6 // n, CROP, dev)
                    rows[f"finetune_{n}"].append(scores(Yt, v))
            print(day, "block", b, {k: round(v[-1]["in22"], 2) for k, v in rows.items() if v}, flush=True)
        out["days"][day] = {k: {m: float(np.mean([r[m] for r in v])) for m in ("in22", "in45", "r2")} | {"n": len(v)}
                            for k, v in rows.items()}
    agg = {k: {m: float(np.mean([out["days"][d][k][m] for d in DAYS])) for m in ("in22", "in45", "r2")}
           for k in out["days"][next(iter(DAYS))]}
    out["mean_over_days"] = agg
    # same-day reference: the base model's held-out accuracy on its own training session (models.py "cnn")
    S.RES.mkdir(parents=True, exist_ok=True)
    (S.RES / "calibration_curve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["mean_over_days"], indent=1))
    figure(out)


def figure(out) -> None:
    """Plain journal-style plot: boxed axes, inward ticks, framed legend, no value labels."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 14, "axes.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "xtick.major.size": 5, "ytick.major.size": 5,
                         "ytick.minor.visible": True, "ytick.minor.size": 2.5, "ytick.minor.right": True,
                         "legend.fontsize": 12, "legend.edgecolor": "0.3", "legend.fancybox": False,
                         "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ns = np.array([0, 8, 16, 24])
    keys = ["as_is", "finetune_1", "finetune_2", "finetune_3"]
    days = list(out["days"])
    per = np.array([[out["days"][d][k]["in22"] for k in keys] for d in days]) * 100
    mean = per.mean(0)
    lineCol = "#1f4e79"
    ax.errorbar(ns, mean, yerr=[mean - per.min(0), per.max(0) - mean], fmt="-o", color=lineCol, ms=7, lw=1.8,
                capsize=4, elinewidth=1.2, label="Fine-tuned on the new day's trials")
    normDays = np.array([out["days"][d]["normalization_only"]["in22"] for d in days]) * 100
    nm = normDays.mean()
    ax.errorbar([8], [nm], yerr=[[nm - normDays.min()], [normDays.max() - nm]], fmt="s", ms=7, mfc="white",
                mec="0.25", mew=1.4, color="0.25", capsize=4, elinewidth=1.2,
                label="Input re-normalized only (no training)")
    ref = out.get("same_day_in22")
    if ref:
        ax.axhline(ref * 100, color="0.35", lw=1.2, ls="--", label=f"Same-session accuracy ({100 * ref:.0f}%)")
    ax.axhline(12.5, color="0.55", lw=1.0, ls=":", label="Chance (12.5%)")
    ax.set_xticks(ns, ["0\n(previous\nday's model)", "8\n(1.5 min)", "16\n(3 min)", "24\n(4.5 min)"])
    ax.set_xlabel("Calibration trials recorded on the new day")
    ax.set_ylabel("Direction accuracy (%, within \u00b122.5\u00b0)")
    ax.set_xlim(-2, 26)
    ax.set_ylim(0, 100)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in l if x.startswith("Fine")] + [l.index(x) for x in l if x.startswith("Input")] + \
        [l.index(x) for x in l if x.startswith("Same")] + [l.index(x) for x in l if x.startswith("Chance")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower right", framealpha=1)
    fig.tight_layout()
    S.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(S.FIG / f"calibration_curve.{ext}", dpi=250)
    plt.close(fig)
    print("wrote figures/calibration_curve.png/.svg")


if __name__ == "__main__":
    if "--figure-only" in sys.argv:
        o = json.loads((S.RES / "calibration_curve.json").read_text())
        figure(o)
    else:
        main()
