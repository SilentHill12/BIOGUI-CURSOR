"""
Loss curves of the MLP and the CNN from analysis/decoder_quickstart.py: training and
held-out loss after every epoch, one thin line per fold (held-out block) and their mean.

    python analysis/plot_losses.py Data/analysis/<subject>_<stamp>_velocity/losses_quickstart.npz

Loss is the MSE of the standardized velocity (vx, vy), both curves computed in eval mode
(no dropout), so 1.0 is what predicting the training mean scores. The held-out curve is
for diagnosis only: nothing in the training uses it.
"""

import argparse
import os

import numpy as np

TRAIN, HELD_OUT = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("losses")
    ap.add_argument("--out")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(args.losses)
    folds = d["folds"]
    models = [k[len("loss_"):] for k in d.files if k.startswith("loss_")]
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.4), squeeze=False)
    for ax, mo in zip(axes[0], models):
        L = d[f"loss_{mo}"]  # (nFolds, epochs, 2)
        ep = np.arange(1, L.shape[1] + 1)
        for k, (color, label) in enumerate(((TRAIN, "training"), (HELD_OUT, "held-out block"))):
            for f in range(len(L)):
                ax.plot(ep, L[f, :, k], color=color, lw=0.8, alpha=0.3)
            mean = L[:, :, k].mean(0)
            ax.plot(ep, mean, color=color, lw=2, label=f"{label} (mean of {len(L)} folds)")
            ax.annotate(f"{label} {mean[-1]:.2f}", (ep[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        held = L[:, :, 1].mean(0)
        best = int(np.argmin(held))
        ax.plot(ep[best], held[best], "o", ms=8, color=HELD_OUT, mec="white", mew=2, zorder=3)
        ax.annotate(f"lowest held-out {held[best]:.2f}\nat epoch {ep[best]}", (ep[best], held[best]),
                    xytext=(0, -26), textcoords="offset points", ha="center", va="top", fontsize=8, color=INK_2)
        ax.set_yscale("log")
        ax.set_xlim(1, ep[-1] * 1.18)
        ax.set_xlabel("epoch", color=INK_2)
        ax.set_ylabel("MSE, standardized velocity (log)", color=INK_2)
        ax.set_title(f"{mo}", fontsize=10, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=INK_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(f"Loss per epoch; thin lines: one per held-out block ({', '.join(str(int(f)) for f in folds)})",
                 fontsize=10, color=INK)
    fig.tight_layout()
    out = args.out or os.path.join(os.path.dirname(args.losses), "losses_quickstart.png")
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
