"""
How well a CAUSAL decoder could do: velocity decoding and time-to-direction using
only past EMG, compared with the offline (non-causal) reference.

    python analysis/causal_check.py Data/aligned/subject0_<stamp>_aligned.npz --drop-channels 2 6 7

Conditions (all with block-wise cross-validation, 8 folds of 8 trials):
- offline: zero-phase filters, 200 ms windows centred on their time (reference);
- causal 200 / 100 ms: forward-only filters, trailing windows, scale from the START screen;
- causal 200 ms + running level: additionally divide all channels by ONE running
  estimate of overall EMG level (exponential average over the past `--level-tau` s),
  which removes slow drift without touching the channels' relative amplitude.

Velocity: ridge from envelopes to the planned cursor velocity (vx, vy) and speed. The
lag (EMG at t paired with cursor velocity at t - lag) is chosen INSIDE the training
blocks of each fold, never on the held-out block. Smoothing, when applied, is a causal
moving average.

Time to direction: an LDA trained on move-out windows (label = target) classifies
every window of the held-out trials; accuracy is reported against time since the
target lit up (cue). "single window" uses only the current window; "accumulated"
averages the classifier's evidence over all windows since the cue (still causal).
The classifier uses no phase information at test time; the cue time is only used to
line up the report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import RidgeCV

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.features import KIND_START, KIND_TRIAL, Envelopes, compute_envelopes  # noqa: E402
from analysis.common import ALPHAS, r2, ridge  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def velocity(env: Envelopes, lag_s: float) -> np.ndarray:
    """(vx, vy, speed) of the planned cursor at each window time minus lag_s."""
    h = 0.025
    v = (env.labels(lag_s - h) - env.labels(lag_s + h)) / (2 * h)
    return np.column_stack([v, np.hypot(v[:, 0], v[:, 1])])


def running_level(env: Envelopes, tau_s: float) -> np.ndarray:
    """Causal exponential average of the mean envelope over channels, started on the START screen."""
    level = env.rms.mean(axis=1)
    a = env.step_s / tau_s
    out = np.empty_like(level)
    start = env.kind == KIND_START
    cur = level[start].mean() if start.any() else level[0]
    for i, v in enumerate(level):
        out[i] = cur  # only windows before this one
        cur = (1 - a) * cur + a * v
    return out


def smooth_within(Y, groups, n):
    """Causal moving average over n windows, restarted in each group (trial)."""
    if n <= 1:
        return Y
    out = Y.copy()
    for g in np.unique(groups):
        idx = np.nonzero(groups == g)[0]
        c = np.cumsum(np.vstack([np.zeros((1, Y.shape[1])), Y[idx]]), axis=0)
        k = np.arange(1, len(idx) + 1)
        lo = np.maximum(k - n, 0)
        out[idx] = (c[k] - c[lo]) / (k - lo)[:, None]
    return out


def nested_velocity(F, Ys, blocks):
    """Held-out predictions with the lag chosen inside each fold's training blocks."""
    n = len(F)
    Yhat, Ytrue = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    chosen = []
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        best, bestScore = None, -np.inf
        for lag, Y in Ys.items():
            pred = np.full((tr.sum(), 2), np.nan)
            trIdx = np.nonzero(tr)[0]
            for b2 in np.unique(blocks[tr]):
                i_tr, i_te = trIdx[blocks[tr] != b2], trIdx[blocks[tr] == b2]
                pred[blocks[tr] == b2] = RidgeCV(alphas=ALPHAS).fit(F[i_tr], Y[i_tr, :2]).predict(F[i_te])
            score = np.mean(r2(Y[tr, :2], pred))
            if score > bestScore:
                best, bestScore = lag, score
        chosen.append(best)
        Y = Ys[best]
        Yhat[te] = ridge(F[tr], Y[tr], blocks[tr]).predict(F[te])
        Ytrue[te] = Y[te]
    return Ytrue, Yhat, chosen


def time_to_direction(env: Envelopes, F, m, taus_ms):
    """Accuracy vs time since cue, single-window and accumulated."""
    trialW, blockW, targetW, phaseW = env.trial[m], env.block[m], env.target[m], env.phase[m]
    tW = env.t_task[m]
    single = {t: [] for t in taus_ms}
    accum = {t: [] for t in taus_ms}
    for b in np.unique(blockW):
        tr = (blockW != b) & (phaseW == 3)
        clf = LDA(solver="lsqr", shrinkage="auto").fit(F[tr], targetW[tr])
        for trial in np.unique(trialW[blockW == b]):
            w = np.nonzero(trialW == trial)[0]
            cueW = w[phaseW[w] == 2]
            if len(cueW) == 0:
                continue
            tCue = tW[cueW[0]]
            after = w[tW[w] >= tCue]
            logp = clf.predict_log_proba(F[after])
            truth = targetW[w[0]]
            for tau in taus_ms:
                k = np.searchsorted(tW[after] - tCue, tau / 1000, side="right") - 1
                if k < 0:
                    continue
                single[tau].append(clf.classes_[np.argmax(logp[k])] == truth)
                accum[tau].append(clf.classes_[np.argmax(logp[: k + 1].sum(0))] == truth)
    return ({t: float(np.mean(v)) for t, v in single.items()},
            {t: float(np.mean(v)) for t, v in accum.items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aligned")
    p.add_argument("--drop-channels", type=int, nargs="*", default=[])
    p.add_argument("--lags-ms", type=int, nargs="*", default=list(range(0, 501, 50)))
    p.add_argument("--level-tau", type=float, default=30.0, help="running level time constant (s)")
    p.add_argument("--out")
    args = p.parse_args()

    meta = json.loads(str(np.load(args.aligned)["meta"]))
    name = f"{meta['subject']}_{meta['stamp']}"
    outDir = args.out or str(REPO / "Data" / "analysis" / f"{name}_causal")
    os.makedirs(outDir, exist_ok=True)

    conditions = {
        "offline 200 ms centred": dict(causal=False, win_s=0.2, level=False),
        "causal 200 ms trailing": dict(causal=True, win_s=0.2, level=False),
        "causal 100 ms trailing": dict(causal=True, win_s=0.1, level=False),
        "causal 200 ms + running level": dict(causal=True, win_s=0.2, level=True),
    }
    report = {"conditions": {}}
    print(f"{name}: channels kept {[c for c in range(16) if c not in args.drop_channels]}")
    print("velocity decoding, held-out R^2 (lag chosen inside training blocks); smoothing = causal moving average")
    print(f"  {'condition':32s} {'lags chosen (ms)':22s} {'vx':>6s} {'vy':>6s} {'speed':>6s} | "
          f"{'smoothed 3: vx':>14s} {'vy':>6s} {'speed':>6s} | per-block speed R^2")
    taus = list(range(0, 3001, 100))
    for cname, c in conditions.items():
        env = compute_envelopes(args.aligned, args.drop_channels, win_s=c["win_s"], causal=c["causal"])
        F = env.rms / running_level(env, args.level_tau)[:, None] if c["level"] else env.rms
        m = env.kind == KIND_TRIAL
        Fm, blocks, trials = F[m], env.block[m], env.trial[m]
        Ys = {lag: velocity(env, lag / 1000)[m] for lag in args.lags_ms}
        Ytrue, Yhat, chosen = nested_velocity(Fm, Ys, blocks)
        s = r2(Ytrue, Yhat)
        s3 = r2(Ytrue, smooth_within(Yhat, trials, 3))
        perBlock = [float(r2(Ytrue[blocks == b, 2:], Yhat[blocks == b, 2:])[0]) for b in range(8)]
        single, accum = time_to_direction(env, np.log(Fm), m, taus)
        report["conditions"][cname] = {
            "lags_chosen_ms": chosen, "r2": s.tolist(), "r2_smoothed3": s3.tolist(),
            "speed_r2_per_block": perBlock, "direction_single": single, "direction_accumulated": accum,
            "global_scale": env.scale,
        }
        print(f"  {cname:32s} {str(sorted(set(chosen))):22s} {s[0]:6.3f} {s[1]:6.3f} {s[2]:6.3f} | "
              f"{s3[0]:14.3f} {s3[1]:6.3f} {s3[2]:6.3f} | " + " ".join(f"{v:5.2f}" for v in perBlock))

    print("\ntime to direction: % of held-out trials whose target is identified, vs time since the target lit up")
    print("  (cue 0-500 ms; cursor moves 500-2500 ms; chance 12.5%)")
    show = [0, 300, 500, 700, 900, 1100, 1300, 1500, 2000, 2500, 3000]
    print(f"  {'condition':32s} " + " ".join(f"{t:>5d}" for t in show))
    for cname, r in report["conditions"].items():
        for kind in ("single", "accumulated"):
            vals = r[f"direction_{kind}"]
            print(f"  {(cname + ', ' + kind)[:44]:44s}"[:46] + " ".join(f"{100 * vals[t]:5.0f}" for t in show))

    with open(os.path.join(outDir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    plot(outDir, report, taus)
    print(f"\nwrote {outDir}")


def plot(outDir, report, taus):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for i, (cname, r) in enumerate(report["conditions"].items()):
        for j, kind in enumerate(("single", "accumulated")):
            v = r[f"direction_{kind}"]
            ax[j].plot(taus, [100 * v[t] for t in taus], label=cname, color=f"C{i}")
    for j, kind in enumerate(("single window", "accumulated since cue")):
        ax[j].axhline(12.5, color="gray", ls=":")
        ax[j].axvspan(0, 500, color="gold", alpha=0.15)
        ax[j].axvspan(500, 2500, color="gray", alpha=0.08)
        ax[j].set(title=f"time to direction ({kind})", xlabel="ms since target lit (cue: yellow, move out: gray)")
    ax[0].set_ylabel("% trials, target identified")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outDir, "time_to_direction.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
