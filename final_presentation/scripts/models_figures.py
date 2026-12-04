"""
Figures from results/models_summary.json (models.py report), plus each decoder's size and cost.

    python final_presentation/scripts/models_figures.py

- figures/decoders        decoder comparison: velocity R^2 and direction (same day), direction on
                          replayed closed-loop EMG; seeds as small dots, mean as the large one
- figures/features        feature sets: direction same day / closed-loop replay / new day
- figures/channels        ear only / neck only / both: direction and clicks
- results/decoder_cost.json  parameters and CPU time per 50 ms update (one causal step, 1 thread)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))
sys.path.insert(0, str(S.REPO / "analysis"))

DECODERS = [("ridge", "Ridge regression"), ("kalman", "Kalman filter"), ("mlp", "MLP"), ("gru", "GRU (recurrent)"),
            ("cnn", "Causal CNN"), ("cnn_lkf", "CNN + Kalman"), ("cnn_d32", "CNN, 6 s memory")]
LINEAR = {"ridge", "kalman"}


def cost() -> dict:
    """Parameters and CPU time of one live update (14 inputs), single thread."""
    import torch
    from analysis.clench_detect import ClenchCNN
    from analysis.recurrent import RecurrentDecoder
    from biogui.modules.center_out.decoder import _KalmanFilter

    torch.set_num_threads(1)
    nIn = 14
    out = {}

    def timeit(fn, n=300):
        fn()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t) / n * 1000

    w = np.random.randn(nIn * 4, 2)
    x = np.random.randn(nIn * 4)
    out["ridge"] = {"params": int(w.size + 2), "ms": timeit(lambda: x @ w)}
    p = {"A": np.eye(4) * 0.78, "W": np.eye(4) * 0.1, "C": np.random.randn(nIn, 4), "d": np.zeros(nIn),
         "Q": np.eye(nIn), "P0": np.eye(4), "readout": [[1, -1, 0, 0], [0, 0, 1, -1]], "clip": [0, 1, 2, 3]}
    kf = _KalmanFilter(p)
    z = np.random.randn(nIn)
    out["kalman"] = {"params": int(16 + 16 + nIn * 4 + nIn + nIn * nIn), "ms": timeit(lambda: kf.step(z))}
    from sklearn.neural_network import MLPRegressor

    m = MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=5).fit(np.random.randn(200, nIn * 4), np.random.randn(200, 2))
    xx = np.random.randn(1, nIn * 4)
    out["mlp"] = {"params": int(sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)),
                  "ms": timeit(lambda: m.predict(xx))}
    for name, dil in (("cnn", (1, 2, 4, 8)), ("cnn_d32", (1, 2, 4, 8, 16, 32))):
        net = ClenchCNN(nIn, dilations=dil).eval()
        rf = 1 + 2 * sum(dil)
        xt = torch.randn(1, nIn, rf)
        with torch.no_grad():
            out[name] = {"params": int(sum(q.numel() for q in net.parameters())), "ms": timeit(lambda: net(xt)),
                         "memory_s": rf * 0.05}
    out["cnn_lkf"] = {"params": out["cnn"]["params"] + 16 + 16 + 32 * 4 + 32 + 32 * 32,
                      "ms": out["cnn"]["ms"] + timeit(lambda: _KalmanFilter({**p, "C": np.random.randn(32, 4),
                                                                              "d": np.zeros(32), "Q": np.eye(32)}).step(
                          np.random.randn(32)))}
    g = RecurrentDecoder(nIn, nHidden=64).eval()
    st = None
    xg = torch.randn(1, nIn, 1)

    def gstep():
        nonlocal st
        with torch.no_grad():
            _, st = g(xg, st, returnState=True)

    out["gru"] = {"params": int(sum(q.numel() for q in g.parameters())), "ms": timeit(gstep)}
    return out


def dots(ax, rows, key, order, scale=100.0, color=S.BLUE):
    for i, (k, _) in enumerate(order):
        if k not in rows:
            continue
        r = rows[k]
        vals = [p[key] * scale for p in r["per_seed"] if key in p]
        if not vals:
            continue
        col = S.MUTED if k in LINEAR else color
        ax.plot(vals, [i] * len(vals), "o", ms=6, color=col, alpha=0.45, zorder=2)
        mu = float(np.mean(vals))
        ax.plot(mu, i, "o", ms=14, color=col, zorder=3)
        ax.text(mu, i - 0.36, f"{mu:.0f}" if scale == 100 else f"{mu:.2f}", ha="center", va="bottom",
                fontsize=13, color=S.INK)


def liveReference() -> float:
    """Direction within 22.5 deg of the decoder that actually ran on the replayed run (its logged outputs)."""
    import eight_target as E

    c = E._load("cl8")
    return E.score_cl8(c, c["vdec"])["cl_in22"]


def decodersFigure(rows, cst) -> None:
    import matplotlib.pyplot as plt

    S.setup(15)
    order = [d for d in DECODERS if d[0] in rows]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.6), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.8], "wspace": 0.12})
    panels = [("same_r2", "Velocity R²\nsame day, held out", 1.0, (0, 1)),
              ("same_in22", "Direction within ±22.5° (%)\nsame day, held out", 100.0, (0, 100)),
              ("cl_in22", "Direction within ±22.5° (%)\nreplayed closed-loop EMG", 100.0, (0, 100))]
    for ax, (key, title, scale, lim) in zip(axes, panels):
        dots(ax, rows, key, order, scale)
        ax.set_xlim(*lim)
        ax.set_title(title, fontsize=14.5)
        ax.xaxis.grid(True, color=S.GRID, lw=0.9)
        ax.set_axisbelow(True)
        if scale == 100:
            ax.axvline(12.5, color=S.INK2, lw=1, ls=(0, (2, 3)))
    live = liveReference()
    axes[2].axvline(live * 100, color=S.ORANGE, lw=2, ls=(0, (4, 2)), zorder=1)
    axes[2].text(live * 100 + 1.5, len(order) - 0.55, f"decoder that ran\nlive: {100 * live:.0f}%", fontsize=12.5,
                 color=S.INK2, va="bottom")
    axes[0].set_yticks(range(len(order)), [n for _, n in order], fontsize=15)
    axes[0].set_ylim(len(order) - 0.5, -0.8)
    ax = axes[3]
    ax.set_title("Size and cost\nper 50 ms update", fontsize=14.5)
    for i, (k, _) in enumerate(order):
        c = cst.get(k)
        if c:
            ax.text(0.0, i, f"{c['params'] / 1000:.1f}k params", va="center", fontsize=13.5, color=S.INK)
            ax.text(0.62, i, "<0.01 ms" if c["ms"] < 0.01 else f"{c['ms']:.2f} ms", va="center", fontsize=13.5,
                    color=S.INK)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    S.save(fig, "decoders")


def featuresFigure(rows) -> None:
    import matplotlib.pyplot as plt

    S.setup(16)
    feats = [("cnn_logrms", "Log RMS"), ("cnn", "Channel ratios\n+ loudness"), ("cnn_ll", "Ratios + loudness\n+ line length")]
    feats = [f for f in feats if f[0] in rows]
    tests = [("same_in22", "same day (held out)"), ("cl_in22", "replayed closed loop"), ("newday_in22", "new day, no recalibration")]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    w = 0.26
    for j, (key, lab) in enumerate(tests):
        for i, (k, _) in enumerate(feats):
            r = rows[k]
            mu, sd = r["mean"].get(key, np.nan) * 100, r["sd"].get(key, 0) * 100
            x = i + (j - 1) * w
            ax.bar(x, mu, w - 0.04, color=S.SERIES[j], zorder=2, label=lab if i == 0 else None)
            ax.errorbar(x, mu, sd, color=S.INK, lw=1.4, capsize=0, zorder=3)
            ax.text(x, mu + sd + 1.5, f"{mu:.0f}", ha="center", va="bottom", fontsize=13, color=S.INK)
    ax.axhline(12.5, color=S.INK2, lw=1, ls=(0, (2, 3)))
    ax.set_xticks(range(len(feats)), [n for _, n in feats], fontsize=15)
    ax.set_ylabel("Direction within ±22.5° (%)")
    ax.set_ylim(0, 105)
    S.ygrid(ax)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.17), fontsize=14)
    S.save(fig, "features")


def channelsFigure(rows) -> None:
    import matplotlib.pyplot as plt

    S.setup(16)
    sets = [("cnn_ear", "Ear only\n(5 ch)"), ("cnn_neck", "Neck only\n(8 ch)"), ("cnn", "Both\n(13 ch)")]
    sets = [s for s in sets if s[0] in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"wspace": 0.35})
    x = np.arange(len(sets))
    for ax, key, lab, scale, col in ((a1, "same_in22", "Tongue direction\nwithin ±22.5° (%)", 100, S.BLUE),
                                     (a2, "click_false_per_min", "False clicks per minute\n(all 64 clenches caught)", 1,
                                      S.ORANGE)):
        for i, (k, _) in enumerate(sets):
            r = rows[k]
            mu, sd = r["mean"][key] * scale, r["sd"][key] * scale
            ax.bar(i, mu, 0.6, color=col, zorder=2)
            ax.errorbar(i, mu, sd, color=S.INK, lw=1.4, zorder=3)
            txt = f"{mu:.0f}" if scale == 100 else f"{mu:.2f}"
            ax.text(i, mu + sd + (2 if scale == 100 else 0.03), txt, ha="center", va="bottom", fontsize=14, color=S.INK)
        ax.set_xticks(x, [n for _, n in sets], fontsize=15)
        ax.set_ylabel(lab)
        S.ygrid(ax)
    a1.set_ylim(0, 105)
    a1.axhline(12.5, color=S.INK2, lw=1, ls=(0, (2, 3)))
    a2.set_ylim(0, 1.3)
    S.save(fig, "channels")


def decodersSimple(rows) -> None:
    """One panel for a general audience: same-day direction accuracy, five decoders, plain names."""
    import matplotlib.pyplot as plt

    S.setup(17)
    order = [("ridge", "Straight-line model\n(ridge regression)"), ("kalman", "Kalman filter\n(classic BCI method)"),
             ("mlp", "Small neural network\n(MLP)"), ("gru", "Neural network with memory\n(GRU)"),
             ("cnn", "Neural network over time\n(CNN, ours)")]
    order = [o for o in order if o[0] in rows]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for i, (k, _) in enumerate(order):
        mu = rows[k]["mean"]["same_in22"] * 100
        col = S.BLUE if k == "cnn" else (S.MUTED if k in LINEAR else "#9ec5f4")
        ax.barh(i, mu, 0.62, color=col, zorder=2)
        ax.text(mu + 1.2, i, f"{mu:.0f}%", va="center", fontsize=18, color=S.INK, fontweight="bold" if k == "cnn" else None)
    ax.axvline(12.5, color=S.INK2, lw=1.2, ls=(0, (2, 3)))
    ax.text(13.5, len(order) - 0.45, "random guessing", fontsize=13, color=S.INK2, va="bottom")
    ax.set_yticks(range(len(order)), [n for _, n in order], fontsize=16)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Movements decoded in the right direction (%)")
    ax.xaxis.grid(True, color=S.GRID, lw=0.9)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    S.save(fig, "decoders_simple")


def main() -> None:
    rows = json.loads((S.RES / "models_summary.json").read_text())
    cf = S.RES / "decoder_cost.json"
    if "--recost" in sys.argv or not cf.exists():
        cf.write_text(json.dumps(cost(), indent=1), encoding="utf-8")
    cst = json.loads(cf.read_text())
    print(json.dumps(cst, indent=1))
    decodersFigure(rows, cst)
    featuresFigure(rows)
    channelsFigure(rows)
    decodersSimple(rows)


if __name__ == "__main__":
    main()
