"""
Center-out trajectories from decoded velocity: integrate each held-out trial's
decoded (vx, vy) from the centre, as a velocity-mode cursor would move.

    python analysis/plot_trajectories.py Data/analysis/<subject>_<stamp>_velocity/predictions_without_block1.npz

Rows: models (default ridge and MLP). Columns:
  1. reach: every trial, integrated from the cue to the end of the target hold;
  2. reach: mean path per target, with the scripted reference (dashed);
  3. whole trial (reach, hold, return, end hold): mean path per target.
Integration uses the decoder's 50 ms windows; the label paths are integrated the
same way, so the scripted reference reaches the target circle.
"""

import argparse
import os

import numpy as np

R = 0.7  # target radius in the task


def paths(t, trial, phase, v, step, phases):
    """Integrated path per trial over the given phases, starting at the centre."""
    out = {}
    for tr in np.unique(trial):
        w = np.nonzero((trial == tr) & np.isin(phase, phases))[0]
        w = w[np.argsort(t[w])]
        out[int(tr)] = np.vstack([[0.0, 0.0], np.cumsum(v[w] * step, axis=0)])
    return out


def mean_path(ps, n=200):
    """Average paths after resampling each to n points."""
    rs = []
    for p in ps:
        s = np.linspace(0, len(p) - 1, n)
        rs.append(np.column_stack([np.interp(s, np.arange(len(p)), p[:, i]) for i in (0, 1)]))
    return np.mean(rs, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("--models", nargs="*", default=["ridge", "MLP"])
    ap.add_argument("--out")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(args.predictions)
    names = list(d["models"])
    t, trial, phase, target, step = d["t_task"], d["trial"], d["phase"], d["target"], float(d["step_s"])
    tgtOf = {int(tr): int(target[trial == tr][0]) for tr in np.unique(trial)}
    colors = {k: plt.cm.hsv((k - 1) / 8) for k in range(1, 9)}
    angles = np.arange(8) * np.pi / 4

    fig, axes = plt.subplots(len(args.models), 3, figsize=(13, 4.4 * len(args.models)), squeeze=False)
    refOut = paths(t, trial, phase, d["y_true"], step, [2, 3, 4])
    refAll = paths(t, trial, phase, d["y_true"], step, [1, 2, 3, 4, 5, 6])
    for row, mo in enumerate(args.models):
        v = d[f"pred_{names.index(mo)}"]
        pOut = paths(t, trial, phase, v, step, [2, 3, 4])
        pAll = paths(t, trial, phase, v, step, [1, 2, 3, 4, 5, 6])
        for ax in axes[row]:
            for k, a in enumerate(angles):
                ax.add_patch(plt.Circle((R * np.cos(a), R * np.sin(a)), 0.12, fill=False, color=colors[k + 1], lw=1.5))
            ax.plot(0, 0, "k+", ms=10)
            ax.set_aspect("equal")
            ax.set_xlim(-1.3, 1.3)
            ax.set_ylim(-1.3, 1.3)
            ax.grid(alpha=0.2)
        for tr, p in pOut.items():
            axes[row, 0].plot(p[:, 0], p[:, 1], color=colors[tgtOf[tr]], lw=0.8, alpha=0.6)
            axes[row, 0].plot(*p[-1], "o", color=colors[tgtOf[tr]], ms=3)
        for k in range(1, 9):
            trs = [tr for tr in pOut if tgtOf[tr] == k]
            mo_ = mean_path([pOut[tr] for tr in trs])
            ref = mean_path([refOut[tr] for tr in trs])
            axes[row, 1].plot(ref[:, 0], ref[:, 1], "--", color="gray", lw=1)
            axes[row, 1].plot(mo_[:, 0], mo_[:, 1], color=colors[k], lw=2.5)
            mAll = mean_path([pAll[tr] for tr in trs], 400)
            axes[row, 2].plot(mAll[:, 0], mAll[:, 1], color=colors[k], lw=2)
            axes[row, 2].plot(*mAll[-1], "s", color=colors[k], ms=5)
        # endpoint error summary
        ends = np.array([pOut[tr][-1] for tr in pOut])
        tg = np.array([[R * np.cos(angles[tgtOf[tr] - 1]), R * np.sin(angles[tgtOf[tr] - 1])] for tr in pOut])
        angErr = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(ends[:, 1], ends[:, 0]) - np.arctan2(tg[:, 1], tg[:, 0]))))))
        nearest = np.mean(angErr < 22.5)
        axes[row, 0].set_title(f"{mo}: reach, each trial (n={len(pOut)})\nendpoint direction error median "
                               f"{np.median(angErr):.0f}°, nearest target {100 * nearest:.0f}%", fontsize=9)
        axes[row, 1].set_title(f"{mo}: reach, mean per target\n(dashed: scripted reference)", fontsize=9)
        axes[row, 2].set_title(f"{mo}: whole trial (out, hold, back), mean per target\n(square: where it ends)", fontsize=9)
    fig.suptitle("Decoded velocity integrated from the centre; held-out blocks 2-8", fontsize=11)
    fig.tight_layout()
    out = args.out or os.path.join(os.path.dirname(args.predictions), "trajectories.png")
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
