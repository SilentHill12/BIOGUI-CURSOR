"""
EMG "fingerprints": how strongly each working channel activates for each of the 8 tongue
directions and for the jaw clench (subject0, 8-target open-loop session 2026-11-17 16:07, 64 trials).

    python final_presentation/scripts/fingerprints.py

Per channel, 200 ms RMS every 50 ms (20 Hz high-pass, 60 Hz notch and harmonics, zero-phase: this
is a picture of the data, not a decoder input). Activation = mean log RMS over a gesture's windows
minus the channel's resting level (median over the hold-centre phases and rests), in dB. Gestures:
- direction k: the move-out phase of the trials to target k (the subject flicks the tongue toward
  the target while the dot moves);
- clench: the EMG burst of each clench (analysis/clench_detect.clenchBursts).
No per-channel normalization: channels keep their relative size.

Writes figures/emg_fingerprints and results/emg_fingerprints.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))
from analysis.clench_detect import clenchBursts  # noqa: E402
from analysis.features import compute_envelopes  # noqa: E402

ALIGNED = S.REPO / "Data" / "aligned" / "subject0_2026-11-17_16-07-15_aligned.npz"
DROP = [2, 6, 7]
NAMES = ["Right", "Up-right", "Up", "Up-left", "Left", "Down-left", "Down", "Down-right"]


def main() -> None:
    env = compute_envelopes(str(ALIGNED), DROP, causal=False)
    L = 20 * np.log10(np.maximum(env.rms, 1e-9))  # dB
    rest = (env.kind == 3) | ((env.kind == 2) & (env.phase == 1))
    base = np.median(L[rest], axis=0)
    rows, counts = [], []
    for k in range(1, 9):
        m = (env.kind == 2) & (env.phase == 3) & (env.target == k)
        rows.append(L[m].mean(0) - base)
        counts.append(int(len(np.unique(env.trial[m]))))
    bursts = clenchBursts(str(ALIGNED), DROP)
    mc = np.zeros(len(env.t_task), bool)
    for _, on, off in bursts:
        mc |= (env.t_task >= on) & (env.t_task <= off)
    rows.append(L[mc].mean(0) - base)
    A = np.array(rows)
    ch = env.channels
    ear = [i for i, c in enumerate(ch) if c < 8]
    neck = [i for i, c in enumerate(ch) if c >= 8]
    order = ear + neck
    A = A[:, order]
    labels = [f"E{ch[i]}" for i in ear] + [f"N{ch[i] - 8}" for i in neck]

    S.RES.mkdir(parents=True, exist_ok=True)
    (S.RES / "emg_fingerprints.json").write_text(json.dumps({
        "session": ALIGNED.name, "channels_recorded_index": [ch[i] for i in order], "labels": labels,
        "rows": NAMES + ["Clench"], "trials_per_direction": counts, "clench_bursts": len(bursts),
        "activation_db": np.round(A, 2).tolist(),
        "pairwise_pattern_correlation_directions": np.round(np.corrcoef(A[:8] - A[:8].mean(0)), 2).tolist(),
    }, indent=1), encoding="utf-8")

    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    S.setup(16)
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    vmax = float(np.ceil(np.abs(A).max()))
    cmap = LinearSegmentedColormap.from_list("div", S.DIV)
    im = ax.imshow(A, cmap=cmap, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    ax.axvline(len(ear) - 0.5, color="white", lw=6)
    ax.axhline(7.5, color="white", lw=6)
    ax.set_xticks(range(len(labels)), labels, fontsize=14)
    ax.set_yticks(range(9), NAMES + ["Jaw clench"], fontsize=16)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text((len(ear) - 1) / 2, -0.85, "Ear (earbud)", ha="center", va="bottom", fontsize=17, fontweight="bold")
    ax.text(len(ear) + (len(neck) - 1) / 2, -0.85, "Neck (neckband)", ha="center", va="bottom", fontsize=17,
            fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Activation vs rest (dB)", fontsize=15, color=S.INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=13, length=0)
    S.save(fig, "emg_fingerprints")
    print(np.round(A, 1))
    decodability(env)


def decodability(env) -> None:
    """
    How separable the 8 directions are from the relative channel pattern alone: per trial, the mean
    over the first 1 s of the move-out phase of the log RMS minus its mean over channels (channel
    ratios) plus that mean (overall loudness), classified by linear discriminant analysis trained
    on the other blocks of 8 trials (leave-one-block-out). A linear sanity check of the signal, not
    the deployed decoder (which regresses continuous velocity).
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

    L = np.log(np.maximum(env.rms, 1e-9))
    R = np.column_stack([L - L.mean(1, keepdims=True), L.mean(1)])
    X, y, tr = [], [], []
    for t in np.unique(env.trial[env.trial > 0]):
        m = (env.trial == t) & (env.phase == 3)
        if not m.any() or not 1 <= int(env.target[m][0]) <= 8:
            continue
        X.append(R[np.nonzero(m)[0][:20]].mean(0))
        y.append(int(env.target[m][0]))
        tr.append(int(t))
    X, y, tr = np.array(X), np.array(y), np.array(tr)
    blk = (tr - 1) // 8
    pred = np.zeros(len(y), int)
    for b in np.unique(blk):
        te = blk == b
        pred[te] = LDA().fit(X[~te], y[~te]).predict(X[te])
    C = np.array([[np.sum((y == i) & (pred == j)) for j in range(1, 9)] for i in range(1, 9)])
    acc = float(np.mean(pred == y))
    res = json.loads((S.RES / "emg_fingerprints.json").read_text())
    res["lda_8way_heldout_trial_accuracy"] = acc
    res["lda_confusion_counts"] = C.tolist()
    res["lda_trials"] = int(len(y))
    (S.RES / "emg_fingerprints.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    S.setup(16)
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.imshow(C, cmap=LinearSegmentedColormap.from_list("seq", S.SEQ), vmin=0, vmax=C.sum(1).max())
    for i in range(8):
        for j in range(8):
            if C[i, j]:
                ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if C[i, j] > 0.55 * C.sum(1).max() else S.INK)
    short = ["R", "UR", "U", "UL", "L", "DL", "D", "DR"]
    ax.set_xticks(range(8), short)
    ax.set_yticks(range(8), short)
    ax.set_xlabel("Predicted direction")
    ax.set_ylabel("True direction")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"{100 * acc:.0f}% of held-out trials (chance 12.5%)", fontsize=16)
    S.save(fig, "direction_decodability")
    print(f"LDA held-out 8-way trial accuracy {acc:.3f}")


if __name__ == "__main__":
    main()
