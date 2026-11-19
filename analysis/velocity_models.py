"""
Causal velocity decoders compared on one session: ridge (floor), NMF synergies ->
ridge, and a small MLP.

    python analysis/velocity_models.py Data/aligned/subject0_<stamp>_aligned.npz --drop-channels 2 6 7

Features (causal, as a live decoder would see them): forward-only filters, 200 ms
trailing RMS windows every 50 ms, all channels divided by one START-screen scale and
by one running level (30 s exponential average of the mean envelope). Relative
channel amplitude is never normalized per channel; the MLP's inputs are log
envelopes standardized with ONE mean and ONE std over all channels.

Labels: planned cursor velocity (vx, vy) at t - lag. Speed and direction are scored
from the decoded (vx, vy).

Validation: leave-one-block-out over blocks of 8 trials. Block 1 (practice-like,
the subject held at the target) is left out of training and testing unless
--include-block1. In each fold the lag is chosen inside the training blocks (ridge),
and every model uses that lag; the MLP's weight decay is chosen on a training block
held out for validation.

Models:
  ridge            current window (13 inputs)
  ridge+history    current + 3 previous windows (52 inputs, 150 ms of history)
  NMF k -> ridge   k synergy activations of the current window
  MLP              current + 3 previous windows, 2 hidden layers of 32, average of 3 seeds
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.causal_check import running_level, smooth_within, velocity  # noqa: E402
from analysis.features import KIND_TRIAL, compute_envelopes  # noqa: E402
from analysis.common import ALPHAS, r2, ridge  # noqa: E402
from analysis.relabel import burst_relabel, summarize  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
HISTORY = 3
MLP_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1]
MLP_SEEDS = [0, 1, 2]


def stack_history(F, n):
    """Current window plus n previous ones (by time index on the full timeline)."""
    cols = [F]
    for k in range(1, n + 1):
        prev = np.vstack([np.repeat(F[:1], k, axis=0), F[:-k]])
        cols.append(prev)
    return np.hstack(cols)


def channel_normalized(X, tr):
    """
    Per-channel normalization (the alternative to keeping relative amplitude), with
    statistics from the training rows only, so it stays causal at run time:
    ridge / ridge+history / MLP inputs are z-scored per column; NMF inputs are divided
    by their per-channel training mean (NMF needs non-negative inputs).
    """
    def z(A):
        mu, sd = A[tr].mean(0), A[tr].std(0)
        return (A - mu) / np.where(sd > 0, sd, 1)

    return {"ridge": z(X["ridge"]), "ridge+history": z(X["ridge+history"]), "mlp": z(X["mlp"]),
            "nmf": X["nmf"] / X["nmf"][tr].mean(0)}


def mlp(alpha, seed):
    return MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", alpha=alpha, learning_rate_init=1e-3,
                        max_iter=200, batch_size=256, random_state=seed)


def scores(Y, Yhat, groups, smooth=1):
    """R^2 for vx, vy, speed; direction agreement while moving."""
    P = smooth_within(Yhat, groups, smooth)
    s = r2(Y, P)
    sp, spHat = np.hypot(Y[:, 0], Y[:, 1]), np.hypot(P[:, 0], P[:, 1])
    moving = sp > 0.2 * sp.max()
    cos = np.sum(Y[moving] * P[moving], axis=1) / (sp[moving] * spHat[moving] + 1e-12)
    return {
        "vx": float(s[0]), "vy": float(s[1]),
        "speed": float(r2(sp[:, None], spHat[:, None])[0]),
        "direction_cos_moving": float(np.mean(cos)),
        "direction_within_45deg_moving": float(np.mean(cos > np.cos(np.pi / 4))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aligned")
    p.add_argument("--drop-channels", type=int, nargs="*", default=[])
    p.add_argument("--lags-ms", type=int, nargs="*", default=list(range(150, 551, 50)))
    p.add_argument("--include-block1", action="store_true")
    p.add_argument("--nmf-k", type=int, nargs="*", default=[4, 6])
    p.add_argument("--relabel", action="store_true",
                   help="train on burst-timed labels (analysis/relabel.py); score on both label sets")
    p.add_argument("--relabel-lags-ms", type=int, nargs="*", default=list(range(0, 301, 50)))
    p.add_argument("--channel-norm", action="store_true",
                   help="normalize each channel separately (training statistics), for comparison")
    p.add_argument("--out")
    args = p.parse_args()

    meta = json.loads(str(np.load(args.aligned)["meta"]))
    name = f"{meta['subject']}_{meta['stamp']}"
    env = compute_envelopes(args.aligned, args.drop_channels, win_s=0.2, causal=True)
    Fenv = env.rms / running_level(env, 30.0)[:, None]  # non-negative, relative amplitude kept
    logF = np.log(np.maximum(Fenv, 1e-9))  # clamped as the live features do
    # ONE mean and ONE std over all channels, from the training blocks of each fold (below)
    Fhist = stack_history(Fenv, HISTORY)
    Lhist = stack_history(logF, HISTORY)

    m = (env.kind == KIND_TRIAL) & (args.include_block1 | (env.block != 0))
    blocks, trials = env.block[m], env.trial[m]
    Ys_script = {lag: velocity(env, lag / 1000)[m][:, :2] for lag in args.lags_ms}
    if args.relabel:
        tG, vG, events = burst_relabel(args.aligned, args.drop_channels)
        Ys_train = {lag: np.column_stack([np.interp(env.t_task[m] - lag / 1000, tG, vG[:, i], left=0, right=0)
                                          for i in (0, 1)]) for lag in args.relabel_lags_ms}
    else:
        Ys_train = Ys_script
    X = {"ridge": Fenv[m], "ridge+history": Fhist[m], "mlp": Lhist[m], "nmf": Fenv[m]}

    def choose_lag(Ys, tr):
        """Lag with the best ridge R^2 inside the training blocks (leave-one-block-out)."""
        trIdx = np.nonzero(tr)[0]
        best, bestS = None, -np.inf
        for lag, Y in Ys.items():
            pred = np.full((tr.sum(), 2), np.nan)
            for b2 in np.unique(blocks[tr]):
                a, c = trIdx[blocks[tr] != b2], blocks[tr] == b2
                pred[c] = RidgeCV(alphas=ALPHAS).fit(X["ridge"][a], Y[a]).predict(X["ridge"][trIdx[c]])
            s = np.mean(r2(Y[tr], pred))
            if s > bestS:
                best, bestS = lag, s
        return best

    models = ["ridge", "ridge+history"] + [f"NMF k={k}" for k in args.nmf_k] + ["MLP"]
    Yhat = {mo: np.full((m.sum(), 2), np.nan) for mo in models}
    Ytrue = np.full((m.sum(), 2), np.nan)
    Yscript = np.full((m.sum(), 2), np.nan)
    chosen, chosenScript, mlpAlpha = [], [], []
    for b in np.unique(blocks):
        tr, te = blocks != b, blocks == b
        best = choose_lag(Ys_train, tr)
        bestScript = choose_lag(Ys_script, tr) if args.relabel else best
        chosen.append(best)
        chosenScript.append(bestScript)
        Y = Ys_train[best]
        Ytrue[te] = Y[te]
        Yscript[te] = Ys_script[bestScript][te]

        Xf = channel_normalized(X, tr) if args.channel_norm else dict(X)
        if not args.channel_norm:  # standardize the MLP's log inputs with this fold's training rows only
            mu, sd = X["mlp"][tr].mean(), X["mlp"][tr].std()
            Xf["mlp"] = (X["mlp"] - mu) / sd
        Yhat["ridge"][te] = ridge(Xf["ridge"][tr], Y[tr], blocks[tr]).predict(Xf["ridge"][te])
        Yhat["ridge+history"][te] = ridge(Xf["ridge+history"][tr], Y[tr], blocks[tr]).predict(Xf["ridge+history"][te])
        for k in args.nmf_k:
            nmf = NMF(n_components=k, init="nndsvda", max_iter=3000, random_state=0, tol=1e-5)
            Wtr = nmf.fit_transform(Xf["nmf"][tr])
            Yhat[f"NMF k={k}"][te] = ridge(Wtr, Y[tr], blocks[tr]).predict(nmf.transform(Xf["nmf"][te]))

        # MLP: weight decay chosen on the last training block, then refit on all training blocks
        valB = np.unique(blocks[tr])[-1]
        fit, val = tr & (blocks != valB), blocks == valB
        bestA = max(MLP_ALPHAS, key=lambda a: np.mean(r2(Y[val], mlp(a, 0).fit(Xf["mlp"][fit], Y[fit]).predict(Xf["mlp"][val]))))
        mlpAlpha.append(bestA)
        Yhat["MLP"][te] = np.mean([mlp(bestA, s).fit(Xf["mlp"][tr], Y[tr]).predict(Xf["mlp"][te]) for s in MLP_SEEDS], axis=0)
        print(f"  fold block {b + 1}: lag {best} ms, MLP weight decay {bestA:g}", flush=True)

    report = {"blocks_used": sorted(int(b) + 1 for b in np.unique(blocks)), "trained_on": "relabelled" if args.relabel
              else "scripted", "lags_chosen_ms": chosen, "scripted_lags_chosen_ms": chosenScript,
              "mlp_alpha_chosen": mlpAlpha, "models": {}}
    if args.relabel:
        report["burst_timing"] = summarize(events)
    report["channel_norm"] = bool(args.channel_norm)
    print(f"\n{name}: causal velocity decoding"
          f"{', PER-CHANNEL normalization' if args.channel_norm else ', relative amplitude kept'}, "
          f"trained on {report['trained_on']} labels, blocks "
          f"{report['blocks_used']} (leave-one-block-out), channels {env.channels}")
    targets = [("relabelled", Ytrue), ("scripted", Yscript)] if args.relabel else [("scripted", Ytrue)]
    for tname, T in targets:
        print(f"  scored against {tname} labels")
        print(f"  {'model':16s} {'vx':>6s} {'vy':>6s} {'speed':>6s} {'dir cos':>8s} {'dir<45°':>8s} | smoothed 3: "
              f"{'vx':>6s} {'vy':>6s} {'speed':>6s} {'dir<45°':>8s}")
        for mo in models:
            s1, s3 = scores(T, Yhat[mo], trials), scores(T, Yhat[mo], trials, 3)
            report["models"].setdefault(mo, {})[tname] = {"raw": s1, "smoothed3": s3}
            print(f"  {mo:16s} {s1['vx']:6.3f} {s1['vy']:6.3f} {s1['speed']:6.3f} {s1['direction_cos_moving']:8.2f} "
                  f"{100 * s1['direction_within_45deg_moving']:7.0f}% |             {s3['vx']:6.3f} {s3['vy']:6.3f} "
                  f"{s3['speed']:6.3f} {100 * s3['direction_within_45deg_moving']:7.0f}%")

    outDir = args.out or str(REPO / "Data" / "analysis" / f"{name}_velocity")
    os.makedirs(outDir, exist_ok=True)
    tag = (("with_block1" if args.include_block1 else "without_block1") + ("_relabel" if args.relabel else "")
           + ("_channelnorm" if args.channel_norm else ""))
    with open(os.path.join(outDir, f"report_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    # Held-out predictions, for plots (e.g. analysis/plot_trajectories.py)
    np.savez(
        os.path.join(outDir, f"predictions_{tag}.npz"),
        t_task=env.t_task[m], trial=trials, target=env.target[m], phase=env.phase[m], step_s=env.step_s,
        y_true=Ytrue, y_scripted=Yscript, models=np.array(models),
        **{f"pred_{i}": Yhat[mo] for i, mo in enumerate(models)},
    )
    print(f"  wrote {outDir}")


if __name__ == "__main__":
    main()
