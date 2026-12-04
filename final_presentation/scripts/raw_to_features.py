"""
Raw EMG -> processed features for the Up and Down tongue directions (subject0, 8-target open-loop session
2026-11-17 16:07, the session the decoders are trained on).

    python final_presentation/scripts/raw_to_features.py

Top row: the raw signal of one trial (only the headset's DC offset removed per channel, so nothing is
hidden), aligned to the start of the move-out (the dot starts moving and the tongue flicks).
Middle row: the same trial after filtering (20 Hz high-pass, 60 Hz notch and harmonics), gray, with its
200 ms RMS envelope (blue).
Bottom row: the processed feature, 200 ms RMS every 50 ms, in dB above the channel's resting level,
averaged over all 8 trials to that target, for every working channel (ear E*, neck N*).
Each trace channel has its own vertical scale, the same in both columns (compare a channel across
columns, not channels with each other). Same colour scale in both heatmaps.

Writes figures/raw_to_features and results/raw_to_features.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))
from analysis.features import _filters, compute_envelopes  # noqa: E402

ALIGNED = S.REPO / "Data" / "aligned" / "subject0_2026-11-17_16-07-15_aligned.npz"
DROP = [2, 6, 7]
DIRS = {"Up": 3, "Down": 7}  # target numbers (1 = 0 deg, counterclockwise)
TITLES = {"Down": "Down target (tongue back)"}
TRACE = ["N1", "N6", "N3", "N4"]  # channels drawn as traces
T0, T1 = -1.0, 2.5  # s around move-out onset
TRIAL_PICK = "median"  # the trial whose envelope is closest to the target's mean


def label(c: int) -> str:
    return f"E{c}" if c < 8 else f"N{c - 8}"


def main() -> None:
    from scipy.signal import sosfiltfilt

    d = np.load(ALIGNED)
    meta = json.loads(str(d["meta"]))
    fs = float(meta["fs_estimated"])
    keep = [c for c in range(16) if c not in DROP]
    emg = d["emg"][:, keep].astype(np.float64)
    t = d["t_task"]
    kind, trial, target, phase = d["kind"], d["trial"], d["target"], d["phase"]
    sos = _filters(fs, 20.0, 60.0, 8)

    env = compute_envelopes(str(ALIGNED), DROP, causal=False)
    L = 20 * np.log10(np.maximum(env.rms, 1e-9))
    rest = (env.kind == 3) | ((env.kind == 2) & (env.phase == 1))
    base = np.median(L[rest], axis=0)
    A = L - base
    ch = env.channels
    order = [i for i, c in enumerate(ch) if c < 8] + [i for i, c in enumerate(ch) if c >= 8]
    labels = [label(ch[i]) for i in order]
    tgrid = np.arange(T0, T1 + 1e-9, env.step_s)

    out = {"session": ALIGNED.name, "labels": labels, "dirs": {}}
    panels = {}
    for name, k in DIRS.items():
        trials = sorted(set(trial[(kind == 2) & (target == k)]))
        onsets = {tr: t[(kind == 2) & (trial == tr) & (phase == 3)][0] for tr in trials}
        # feature: mean over trials of the envelope on a common grid
        stack = np.array([[np.interp(onsets[tr] + tgrid, env.t_task, A[:, j]) for j in order] for tr in trials])
        mean = stack.mean(0)
        err = [np.mean((s - mean) ** 2) for s in stack]
        pick = trials[int(np.argmin(err))]
        on = onsets[pick]
        i0, i1 = np.searchsorted(t, on + T0), np.searchsorted(t, on + T1)
        pad = int(fs)  # filter with a second of context on each side
        seg = emg[max(i0 - pad, 0):i1 + pad]
        filt = sosfiltfilt(sos, seg, axis=0)[i0 - max(i0 - pad, 0):][: i1 - i0]
        raw = emg[i0:i1] - np.median(emg[i0:i1], axis=0)
        # phase boundaries of this trial, relative to onset
        ph = {p: (t[(kind == 2) & (trial == pick) & (phase == p)][[0, -1]] - on).tolist()
              for p in (2, 3, 4, 7) if np.any((kind == 2) & (trial == pick) & (phase == p))}
        # this trial's envelope (linear RMS of the filtered signal, 200 ms centred windows)
        w = int(round(env.win_s * fs))
        c = np.vstack([np.zeros((1, filt.shape[1])), np.cumsum(filt**2, axis=0)])
        lo = np.clip(np.arange(len(filt)) - w // 2, 0, len(filt))
        hi = np.clip(np.arange(len(filt)) + w // 2, 0, len(filt))
        rms = np.sqrt((c[hi] - c[lo]) / np.maximum(hi - lo, 1)[:, None])
        panels[name] = {"tt": t[i0:i1] - on, "raw": raw, "filt": filt, "rms": rms, "mean": mean, "phases": ph}
        out["dirs"][name] = {"target": k, "trials": [int(x) for x in trials], "trace_trial": int(pick),
                             "mean_db_moveout": dict(zip(labels, np.round(
                                 mean[:, (tgrid >= 0) & (tgrid <= 1.5)].mean(1), 1).tolist()))}
    S.RES.mkdir(parents=True, exist_ok=True)
    (S.RES / "raw_to_features.json").write_text(json.dumps(out, indent=1))
    figure(panels, labels, tgrid, keep)


def figure(panels, labels, tgrid, keep) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    S.setup(15)
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.045], height_ratios=[1, 1, 1.25], hspace=0.38, wspace=0.12)
    tr_idx = [keep.index(int(n[1:]) + (8 if n[0] == "N" else 0)) for n in TRACE]
    cmap = LinearSegmentedColormap.from_list("seq", S.SEQ)
    vmax = 25
    names = list(panels)

    def scaleFor(key):  # one scale per channel, shared by both columns
        return np.array([max(np.percentile(np.abs(panels[n][key][:, ci]), 99.5) for n in names) for ci in tr_idx])

    sRaw, sFilt = scaleFor("raw"), scaleFor("filt")
    for col, n in enumerate(names):
        P = panels[n]
        for row, (key, sc, title) in enumerate((("raw", sRaw, "Raw EMG, one trial"),
                                                 ("filt", sFilt, "Filtered, with its activity envelope"))):
            ax = fig.add_subplot(gs[row, col])
            a, b = P["phases"].get(3, (0, 1.5))
            ax.axvspan(0, b, color=S.GRID, alpha=0.6, lw=0, zorder=0)
            for j, ci in enumerate(tr_idx):
                y = -j * 2.2
                ink = S.ORANGE if TRACE[j][0] == "E" else S.INK
                if key == "raw":
                    ax.plot(P["tt"], P[key][:, ci] / sc[j] + y, color=ink, lw=0.45)
                else:
                    ax.plot(P["tt"], P["filt"][:, ci] / sc[j] + y, color=S.MISS, lw=0.4)
                    e = P["rms"][:, ci] / sc[j] * 2.2
                    ax.plot(P["tt"], e + y, color=S.BLUE, lw=2.4)
                if col == 0:
                    ax.text(T0 - 0.06, y, TRACE[j], ha="right", va="center", fontsize=14, color=ink,
                            fontweight="bold")
            ax.set_xlim(T0, T1)
            ax.set_ylim(-(len(tr_idx) - 1) * 2.2 - 1.2, 2.4 if row == 0 else 1.6)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.text(0.5, 1.02, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=14, color=S.INK2)
            if row == 0:
                ax.set_title(TITLES.get(n, f"{n} target"), fontsize=20, fontweight="bold", loc="center", pad=30)
                ax.text(b / 2, 0.985, "tongue moves", ha="center", va="top", fontsize=12, color=S.INK2,
                        transform=ax.get_xaxis_transform())
        ax = fig.add_subplot(gs[2, col])
        im = ax.imshow(P["mean"], aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest",
                       extent=[tgrid[0] - 0.025, tgrid[-1] + 0.025, len(labels) - 0.5, -0.5])
        nEar = sum(l[0] == "E" for l in labels)
        ax.axhline(nEar - 0.5, color="white", lw=4)
        ax.axvline(0, color=S.INK2, lw=1, ls=(0, (4, 3)))
        ax.set_yticks(range(len(labels)), labels if col == 0 else [], fontsize=12)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_xlabel("Time from when the dot starts moving (s)")
        ax.text(0.5, 1.03, "Processed feature: activity per channel, mean of 8 trials", transform=ax.transAxes,
                ha="center", fontsize=14, color=S.INK2)
        if col == 0:
            ax.text(-0.13, (nEar - 1) / 2, "ear", transform=ax.get_yaxis_transform(), rotation=90,
                    ha="center", va="center", fontsize=14, color=S.ORANGE, fontweight="bold")
            ax.text(-0.13, nEar + (len(labels) - nEar - 1) / 2, "neck", transform=ax.get_yaxis_transform(),
                    rotation=90, ha="center", va="center", fontsize=14, color=S.INK, fontweight="bold")
    cax = fig.add_subplot(gs[2, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB above rest")
    cb.outline.set_visible(False)
    S.save(fig, "raw_to_features")


if __name__ == "__main__":
    main()
