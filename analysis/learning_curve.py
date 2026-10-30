"""
Learning curve: held-out velocity R^2 vs number of training blocks (8 trials each).

    python analysis/learning_curve.py Data/aligned/subject0_<stamp>_aligned.npz --drop-channels 2 6 7

Same causal features and models as velocity_models.py (ridge on the current window,
MLP on current + 3 previous windows), scripted labels at a fixed lag (default 300 ms,
the lag chosen in every fold of velocity_models.py) and the MLP's usual weight decay
(0.1), so only the amount of training data changes. Block 1 is left out. For each
held-out block, n training blocks are drawn at random from the other six (several
draws per n); predictions are pooled over held-out blocks for each n and draw.
"""

import argparse
import itertools
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.causal_check import running_level, velocity  # noqa: E402
from analysis.features import KIND_TRIAL, compute_envelopes  # noqa: E402
from analysis.common import r2, ridge  # noqa: E402
from analysis.velocity_models import HISTORY, mlp, stack_history  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aligned")
    ap.add_argument("--drop-channels", type=int, nargs="*", default=[])
    ap.add_argument("--lag-ms", type=int, default=300)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--mlp-alpha", type=float, default=0.1)
    args = ap.parse_args()

    meta = json.loads(str(np.load(args.aligned)["meta"]))
    name = f"{meta['subject']}_{meta['stamp']}"
    env = compute_envelopes(args.aligned, args.drop_channels, win_s=0.2, causal=True)
    Fenv = env.rms / running_level(env, 30.0)[:, None]
    logF = np.log(Fenv)
    logF = (logF - logF.mean()) / logF.std()
    m = (env.kind == KIND_TRIAL) & (env.block != 0)
    blocks = env.block[m]
    X = {"ridge": Fenv[m], "MLP": stack_history(logF, HISTORY)[m]}
    Y = velocity(env, args.lag_ms / 1000)[m][:, :2]
    allB = list(np.unique(blocks))
    rng = np.random.default_rng(0)

    results = {}
    for n in range(1, len(allB)):
        for model in ("ridge", "MLP"):
            draws = []
            for d in range(args.draws):
                Yhat = np.full_like(Y, np.nan)
                for b in allB:
                    others = [x for x in allB if x != b]
                    combos = list(itertools.combinations(others, n))
                    trainB = combos[rng.integers(len(combos))]
                    tr, te = np.isin(blocks, trainB), blocks == b
                    if model == "ridge":
                        Yhat[te] = ridge(X[model][tr], Y[tr], blocks[tr]).predict(X[model][te]) if n > 1 else \
                            ridge(X[model][tr], Y[tr], np.arange(tr.sum()) % 4).predict(X[model][te])
                    else:
                        Yhat[te] = mlp(args.mlp_alpha, d).fit(X[model][tr], Y[tr]).predict(X[model][te])
                draws.append(r2(Y, Yhat).tolist())
            results.setdefault(model, {})[n] = np.mean(draws, axis=0).tolist()
            vx, vy = results[model][n]
            print(f"  {n} training blocks ({8 * n:2d} trials, {n * 8 * 8.5 / 60:4.1f} min of trials)  {model:6s}  "
                  f"vx {vx:6.3f}  vy {vy:6.3f}", flush=True)

    outDir = REPO / "Data" / "analysis" / f"{name}_velocity"
    os.makedirs(outDir, exist_ok=True)
    with open(outDir / "learning_curve.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ns = sorted(results["ridge"])
    for i, model in enumerate(("ridge", "MLP")):
        for j, (lab, ls) in enumerate((("vx", "-"), ("vy", "--"))):
            ax.plot([8 * n for n in ns], [results[model][n][j] for n in ns], ls, marker="o", color=f"C{i}",
                    label=f"{model} {lab}")
    ax.set(xlabel="training trials", ylabel="held-out R²", title="Learning curve (causal velocity decoding)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outDir / "learning_curve.png", dpi=120)
    print(outDir / "learning_curve.png")


if __name__ == "__main__":
    main()
