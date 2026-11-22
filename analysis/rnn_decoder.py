"""
Recurrent (GRU / LSTM) decoders vs the causal CNN, trained on the same open-loop data.

    python analysis/rnn_decoder.py prep
    python analysis/rnn_decoder.py run [--configs cnn_d8 gru64 ...] [--seeds 0 1 2] [--workers 6]
    python analysis/rnn_decoder.py report
    python analysis/rnn_decoder.py curves [--configs ...] [--workers 6]   # loss per epoch -> Data/rnn/curves
    python analysis/rnn_decoder.py save --config gru64_cl --calibration cal9 [--seed 0] [--out models/x.pt]

Models (all: the deployed live inputs, log channel ratios + level, 14 per 50 ms window, standardized per
input; three outputs per window, vx, vy and a clench logit, as analysis/clench_detect.ClenchCNN):
  cnn_d8      ClenchCNN, dilations 1-2-4-8 (receptive field 1.55 s; the "old" deployed architecture)
  cnn_d32     ClenchCNN, dilations 1-..-32 (6.35 s; the "new" d32 architecture, here without line length)
  gru32/64    1x1 input projection (32) -> one GRU layer (32 / 64 units) -> dropout -> linear head
  convgru64   input projection -> two residual causal conv blocks (dilations 1, 2: 0.35 s of local shape)
              -> GRU (64) -> head
  lstm64      as gru64 with an LSTM
  gru64_c256  gru64 trained on 256-window (12.8 s) crops instead of 128 (6.4 s)
  gru64_c32   gru64 trained on 32-window (1.6 s) crops: the state can only learn about 1 s of context
  gru64_warp  gru64 with time-warp augmentation: each training crop resampled in time by a random factor
              0.67-1.5 (labels not rescaled), so the open-loop task's fixed phase durations stop being a cue
  *_cl        the same, pretrained also on the two 2026-11-17 closed-loop runs (15:44, 16:31) with ReFIT-style
              labels (eight_target.prep_closed: the logged decoder speed pointed from the cursor to the goal)
The recurrent models carry their state from window to window (live: one step per window, constant cost),
so their memory is learned rather than fixed by the receptive field. Training: as eight_target.train
(AdamW 1e-3, weight decay 1e-3, 128-window crops, batch 16, velocity MSE + clench BCE), plus for the
recurrent models a burn-in (no loss on the first 10 windows of each crop, where the state starts at 0)
and gradient clipping at 1.

Data (subject0, current mapping; caches as analysis/latent_kalman.py, built by eight_target.prep_open /
prep_closed; closed-loop inputs rebuilt with the 30 s running level, also for runs that had a fixed level):
  pretrain   open loop 2026-11-08 x2, 2026-11-17 15:08 and 16:07 (planned velocity at the session's lag)
  test       (a) new day, no fine-tune: the open-loop calibrations 2026-11-18 18:22, 18:56, 2026-11-19 15:45
             (b) fine-tuned on the day's calibration as the daily workflow does (inputs re-standardized on
                 it, lr 3e-4, 300 / blocks epochs): each calibration block held out in turn (open loop),
                 and the whole calibration -> offline decode of the closed-loop runs after it
                 (18:22 -> 18:27; 18:56 -> 19:03, 19:16; 11-19 15:45 -> 15:52, 16:20, 16:30), scored by
                 eight_target.score_cl8 against the cursor-to-goal direction, next to the decoder that ran
Scores: latent_kalman.open_scores / closed_scores, plus the clench output's ROC AUC on the calibrations.
Mean over seeds. Writes Data/rnn/{cache,preds} and analysis/RNN_RESULTS.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import analysis.eight_target as et  # noqa: E402
import analysis.latent_kalman as lk  # noqa: E402
from analysis.clench_detect import IGNORE, ClenchCNN  # noqa: E402
from analysis.decoder_quickstart import FINETUNE_LR, cutCrops  # noqa: E402
from analysis.recurrent import RecurrentDecoder  # noqa: E402

OUT = REPO / "Data" / "rnn"
# Input featurization: an eight_target.FEATS name (RNN_FEAT=td_ll: RMS + line length, as the line-length CNN);
# its caches are <key>__<feat>.npz next to the base ones (eight_target.prep_feat), labels from the base cache
FEAT = os.environ.get("RNN_FEAT", "base")
OPEN = {**lk.OPEN, "cal9": "subject0_2026-11-19_15-45-33"}
CLOSED = {**lk.CLOSED, "cl4": "sessions/subject0_closed_loop/2026-11-17_15-44-42",
          "cl8": "sessions/subject0_closed_loop/2026-11-17_16-31-37", "cl1552": "sessions/subject0_closed_loop/2026-11-19_15-52-22",
          "cl1620": "sessions/subject0_closed_loop/2026-11-19_16-20-49",
          "cl1630": "sessions/subject0_closed_loop/2026-11-19_16-30-25"}
TRAIN, TRAIN_CLOSED, CALS = ["ol4a", "ol4b", "cal4", "ol8"], ["cl4", "cl8"], ["cal8a", "cal8b", "cal9"]
CAL_FOR = {"cal8a": ["cl1827"], "cal8b": ["cl1903", "cl1916"], "cal9": ["cl1552", "cl1620", "cl1630"]}
EPOCHS, CROP, BATCH, BURN, LR, WD = 150, 128, 16, 10, 1e-3, 1e-3
FT_EPOCHS_PER_6_BLOCKS = 50  # as tools/finetune_session.py

# name: (kind, model kwargs, training options)
CONFIGS = {
    "cnn_d8": ("cnn", {"dilations": (1, 2, 4, 8)}, {}),
    "cnn_d32": ("cnn", {"dilations": (1, 2, 4, 8, 16, 32)}, {}),
    "gru32": ("rnn", {"nHidden": 32}, {}),
    "gru64": ("rnn", {"nHidden": 64}, {}),
    "convgru64": ("rnn", {"nHidden": 64, "convDilations": (1, 2)}, {}),
    "lstm64": ("rnn", {"nHidden": 64, "cell": "lstm"}, {}),
    "gru64_c256": ("rnn", {"nHidden": 64}, {"crop": 256}),
    "gru64_c32": ("rnn", {"nHidden": 64}, {"crop": 32}),
    "gru64_warp": ("rnn", {"nHidden": 64}, {"warp": 1.5}),
}
for _c in ("cnn_d8", "cnn_d32", "gru64", "gru64_c32", "gru64_warp"):
    CONFIGS[f"{_c}_cl"] = (CONFIGS[_c][0], CONFIGS[_c][1], {**CONFIGS[_c][2], "closed": True})


def make_model(cfg, nIn):
    kind, kw, _ = CONFIGS[cfg]
    return ClenchCNN(nIn, **kw) if kind == "cnn" else RecurrentDecoder(nIn, **kw)


# ================================================================ data

def prep():
    et.OUT, et.OPEN, et.CLOSED = OUT, OPEN, CLOSED
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    for k in OPEN:
        if not (OUT / "cache" / f"{k}.npz").exists():
            print(et.prep_open(k), flush=True)
    for k in CLOSED:
        if not (OUT / "cache" / f"{k}.npz").exists():
            print(et.prep_closed(k), flush=True)


def load(key):
    et.OUT = OUT
    c = et._load(key, FEAT)
    if key in OPEN:
        c["V"] = c["Y"][list(c["lag_grid"]).index(int(c["lag"]))].astype(np.float64)
    return c


def seqs_of(key, blocks=None):
    c = load(key)
    return et._openSeqs(c, int(c["lag"]), blocks)


# ================================================================ training

def time_warp(X, Y, M, g, maxFactor):
    """Each crop of (B, C, L) resampled in time by a factor in [1/maxFactor, maxFactor] (log-uniform), from its start."""
    B, _, L = X.shape
    f = torch.exp((torch.rand(B, generator=g) * 2 - 1) * np.log(maxFactor))
    raw = torch.arange(L)[None] * f[:, None]  # (B, L) source positions
    pos = raw.clamp(max=L - 1)
    i0 = pos.floor().long()
    i1, w = (i0 + 1).clamp(max=L - 1), (pos - i0)[:, None]
    lin = lambda A: torch.gather(A, 2, i0[:, None].expand(-1, A.shape[1], -1)) * (1 - w) + \
        torch.gather(A, 2, i1[:, None].expand(-1, A.shape[1], -1)) * w  # noqa: E731
    near = torch.gather(M, 2, pos.round().long()[:, None].expand(-1, M.shape[1], -1)) * (raw <= L - 1)[:, None]
    Yw = lin(Y)
    Yw[:, 2] = (Yw[:, 2] > 0.5).float()  # clench label stays 0/1
    return lin(X), Yw, near


def pretrain_seqs(opt, holdout=None):
    """holdout: {session: [blocks]} left out (for validation curves)."""
    holdout = holdout or {}
    tr = []
    for k in TRAIN:
        nB = int(load(k)["seg"].max()) + 1
        tr += seqs_of(k, [b for b in range(nB) if b not in holdout.get(k, [])])
    if opt.get("closed"):
        tr += sum((et._closedSeqs(load(k)) for k in TRAIN_CLOSED), [])
    return tr


def pretrain(cfg, seed, onEpoch=None, holdout=None):
    """The model of `cfg` trained on its pretraining data; returns (model, stats)."""
    kind, _, opt = CONFIGS[cfg]
    tr = pretrain_seqs(opt, holdout)
    mu, sd = input_stats(tr)
    Yall = np.hstack([Y[:, M] for _, Y, M, _ in tr])
    stats = (mu, sd, Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8)
    torch.manual_seed(seed)
    model = make_model(cfg, mu.shape[0])
    fit(model, tr, stats, EPOCHS, LR, seed, kind == "rnn", opt.get("crop", CROP), opt.get("warp", 0.0),
        None if onEpoch is None else lambda e, loss, m: onEpoch(e, loss, m, stats))
    return model, stats


def fit(model, seqs, stats, epochs, lr, seed, recurrent, crop=CROP, warp=0.0, onEpoch=None):
    """Train in place on [(X (C,T), Y (2,T), mv, yc)] with stats = (mu, sd, ymu, ysd) (as eight_target.train).
    onEpoch(epoch, mean training loss over the epoch's batches, model in eval mode) after each epoch."""
    mu, sd, ymu, ysd = stats
    yc = np.hstack([c for *_, c in seqs])
    posWeight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    T = lambda A: torch.tensor(A, dtype=torch.float32)  # noqa: E731
    data = [(T((X - mu) / sd), T(np.vstack([(Y - ymu) / ysd, np.maximum(c, 0)[None]])), T(np.vstack([M, c != IGNORE])))
            for X, Y, M, c in seqs]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posWeight), reduction="none")
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        losses = []
        crops = cutCrops(data, crop, g)
        for idx in torch.randperm(len(crops), generator=g).split(BATCH):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))
            if warp:
                X, Y, M = time_warp(X, Y, M, g, warp)
            if recurrent:
                M = M.clone()
                M[:, :, :BURN] = 0  # burn-in: the state starts at 0 in each crop
            opt.zero_grad()
            out = model(X)
            mvm, mc = M[:, 0] > 0, M[:, 1] > 0
            if not mvm.any():
                continue
            loss = ((out[:, :2] - Y[:, :2]) ** 2).mean(1)[mvm].mean()
            if mc.any():
                loss = loss + bce(out[:, 2], Y[:, 2])[mc].mean() / posWeight
            loss.backward()
            losses.append(float(loss))
            if recurrent:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if onEpoch is not None:
            model.eval()
            onEpoch(epoch, float(np.mean(losses)), model)
    model.eval()


def input_stats(seqs):
    Xall = np.hstack([X for X, *_ in seqs])
    return Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8


def predict(model, stats, X):
    """X (n, C) of a whole session, one causal pass -> velocity (n, 2), clench probability (n,)."""
    mu, sd, ymu, ysd = stats
    with torch.no_grad():
        o = model(torch.tensor(((X.T - mu) / sd)[None], dtype=torch.float32))[0].numpy()
    return o[:2].T * ysd.T + ymu.T, 1 / (1 + np.exp(-o[2]))


def finetune(model, stats, seqs, seed, recurrent):
    """The daily workflow's fine-tune: inputs re-standardized on the new data, output scale kept, lr 3e-4."""
    import copy
    m = copy.deepcopy(model)
    mu, sd = input_stats(seqs)
    st = (mu, sd, stats[2], stats[3])
    fit(m, seqs, st, max(FT_EPOCHS_PER_6_BLOCKS * 6 // len(seqs), 1), FINETUNE_LR, seed, recurrent)
    return m, st


def clench_auc(c, P):
    from sklearn.metrics import roc_auc_score
    m = c["yc"] != IGNORE
    return float(roc_auc_score(c["yc"][m], P[m])) if len(np.unique(c["yc"][m])) == 2 else float("nan")


def run_job(cfg, seed):
    out = OUT / "preds" / f"{cfg}__s{seed}.json"
    if out.exists():
        return f"{out.name}: exists"
    torch.set_num_threads(2)
    t0 = time.time()
    recurrent = CONFIGS[cfg][0] == "rnn"
    model, stats = pretrain(cfg, seed)
    mu = stats[0]
    res = {"config": cfg, "seed": seed, "params": int(sum(p.numel() for p in model.parameters())), "zero": {},
           "ft_open": {}, "ft_closed": {}}
    preds = {}
    for k in CALS:
        c = load(k)
        V, P = predict(model, stats, c["X"].astype(np.float64))
        res["zero"][k] = {**lk.open_scores(c, V, None), "auc": clench_auc(c, P)}
        # fine-tuned, each block held out
        nB = int(c["seg"].max()) + 1
        Vh, Ph, has = np.zeros_like(V), np.zeros_like(P), np.zeros(len(V), bool)
        for b in range(nB):
            m, st = finetune(model, stats, seqs_of(k, [x for x in range(nB) if x != b]), seed, recurrent)
            v, p = predict(m, st, c["X"].astype(np.float64))
            held = c["seg"] == b
            Vh[held], Ph[held], has[held] = v[held], p[held], True
        ch = {**c, "mv": c["mv"].astype(bool) & has, "yc": np.where(has, c["yc"], IGNORE)}
        res["ft_open"][k] = {**lk.open_scores(ch, Vh, None), "auc": clench_auc(ch, Ph)}
        preds[f"{k}_ft_heldout"] = Vh
        # fine-tuned on the whole calibration -> the closed-loop runs after it
        m, st = finetune(model, stats, seqs_of(k), seed, recurrent)
        for r in CAL_FOR[k]:
            cr = load(r)
            v, p = predict(m, st, cr["X"].astype(np.float64))
            res["ft_closed"][r] = lk.closed_scores(cr, v)
            preds[r] = v
    # inference cost of one live step (one 50 ms window): CNN = whole receptive field, RNN = one step with state
    x1 = torch.zeros(1, mu.shape[0], 1)
    with torch.no_grad():
        if recurrent:
            state, t1 = None, time.perf_counter()
            for _ in range(200):
                _, state = model(x1, state, returnState=True)
        else:
            rf = 1 + 2 * sum(CONFIGS[cfg][1]["dilations"])
            xr, t1 = torch.zeros(1, mu.shape[0], rf), time.perf_counter()
            for _ in range(200):
                model(xr)
    res["step_ms"] = (time.perf_counter() - t1) / 200 * 1000
    res["train_s"] = time.time() - t0
    np.savez_compressed(OUT / "preds" / f"{cfg}__s{seed}.npz", **{k: v.astype(np.float32) for k, v in preds.items()})
    out.write_text(json.dumps(res, indent=1))
    return f"{out.name}: {res['train_s']:.0f} s"


def save(args):
    """Pretrain `config`, fine-tune it on a calibration (all blocks) and write a checkpoint decoder.py loads (RnnDecoder
    or CnnDecoder). Click threshold: the best on the calibration's clench probabilities with each block held out."""
    import subprocess as sp
    from types import SimpleNamespace

    from analysis.clench_detect import REARM_WINDOWS, bestThreshold, clenchBursts

    kind, _, opt = CONFIGS[args.config]
    recurrent = kind == "rnn"
    model, stats = pretrain(args.config, args.seed)
    c = load(args.calibration)
    nB = int(c["seg"].max()) + 1
    P = np.zeros(len(c["t"]))
    for b in range(nB):
        m, st = finetune(model, stats, seqs_of(args.calibration, [x for x in range(nB) if x != b]), args.seed, recurrent)
        P[c["seg"] == b] = predict(m, st, c["X"].astype(np.float64))[1][c["seg"] == b]
    aligned = str(REPO / "Data" / "aligned" / f"{OPEN[args.calibration]}_aligned.npz")
    env = SimpleNamespace(t_task=c["t"], kind=c["kind"], phase=c["phase"], target=c["target"])
    holdMs = 100
    holdN = int(round(holdMs / 1000 / et.BASE_SPEC["step_s"]))
    thr = bestThreshold(env, c["seg"], list(range(nB)), P, clenchBursts(aligned, et.DROP), holdN)
    model, (mu, sd, ymu, ysd) = finetune(model, stats, seqs_of(args.calibration), args.seed, recurrent)
    spec = {**et.BASE_SPEC, **et.FEATS[FEAT]}
    meta = json.loads(str(np.load(aligned)["meta"]))
    commit = sp.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sources = [OPEN[k] for k in TRAIN] + ([CLOSED[k] for k in TRAIN_CLOSED] if opt.get("closed") else [])
    out = args.out or str(REPO / "models" / f"{args.config}_{OPEN[args.calibration]}.pt")
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        ("rnn_config" if recurrent else "cnn_config"): model.config,
        "outputs": ["vx", "vy", "clench"],
        **{k: torch.tensor(np.ravel(v), dtype=torch.float32) for k, v in dict(mu=mu, sd=sd, ymu=ymu, ysd=ysd).items()},
        "features": {"drop_channels": et.DROP, "channels": [ch for ch in range(16) if ch not in et.DROP],
                     "win_s": spec["win_s"], "step_s": spec["step_s"], "causal": True,
                     "running_level_tau_s": spec["level_tau_s"], "log": True, "highpass_hz": spec["highpass_hz"],
                     "lowpass_hz": spec["lowpass_hz"], "notch_hz": spec["notch_hz"], "n_harmonics": spec["n_harmonics"],
                     "ratios": spec["ratios"], "level_input": spec["level_input"], "bands": spec["bands"],
                     "td_features": spec["td_features"], "source": "live", "shared_norm": False,
                     "fs": float(meta["fs_estimated"])},
        "labels": {"kind": "planned cursor velocity (open loop) + ReFIT-style intended velocity (closed loop), clench",
                   "lag_ms": int(c["lag"])},
        "clench": {"threshold": float(thr), "hold_ms": holdMs, "rearm_windows": REARM_WINDOWS},
        "training": {"config": args.config, "sessions": sources, "finetuned_on": OPEN[args.calibration],
                     "epochs": EPOCHS, "seed": args.seed, "git_commit": commit, "script": "analysis/rnn_decoder.py save"},
    }, out)
    print(f"saved {out}: {args.config} seed {args.seed}, fine-tuned on {OPEN[args.calibration]}, click threshold {thr}")


CURVE_OPEN, CURVE_CLOSED, CURVE_HOLDOUT = ["cal8b", "cal9"], ["cl1903", "cl1916", "cl1552"], {"ol8": [6, 7]}


def curve_job(cfg, seed=0):
    """Pretraining loss per epoch: the training loss (velocity MSE + clench BCE, as minimized), and held-out velocity
    MSE (standardized units, one causal pass per session, no fine-tune): same day (the last 2 blocks of 2026-11-17
    16:07, left out of training for these curves), new-day open-loop calibrations, and closed-loop runs against their
    ReFIT labels."""
    out = OUT / "curves" / f"{cfg}__s{seed}.json"
    if out.exists():
        return f"{out.name}: exists"
    torch.set_num_threads(2)
    held = {k: load(k) for k in CURVE_OPEN + CURVE_CLOSED}
    hist = {"train": [], "same": [], "open": [], "closed": []}
    ol8 = load("ol8")
    sameMask = ol8["mv"].astype(bool) & np.isin(ol8["seg"], CURVE_HOLDOUT["ol8"])

    def mse(m, stats, keys, label, mask):
        err = []
        for k in keys:
            c = held[k]
            V, _ = predict(m, stats, c["X"].astype(np.float64))
            w = c[mask].astype(bool)
            err.append((((V[w] - c[label][w]) / stats[3].T) ** 2).mean(1))
        return float(np.mean(np.concatenate(err)))

    def onEpoch(e, loss, m, stats):
        hist["train"].append(loss)
        V, _ = predict(m, stats, ol8["X"].astype(np.float64))
        hist["same"].append(float((((V[sameMask] - ol8["V"][sameMask]) / stats[3].T) ** 2).mean()))
        hist["open"].append(mse(m, stats, CURVE_OPEN, "V", "mv"))
        hist["closed"].append(mse(m, stats, CURVE_CLOSED, "Yrefit", "mv"))

    pretrain(cfg, seed, onEpoch, CURVE_HOLDOUT)
    out.write_text(json.dumps({"config": cfg, "seed": seed, **hist}))
    return f"{out.name}: done"


def curves(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import multiprocessing as mp

    (OUT / "curves").mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(_curve_job, args.configs):
            print(msg, flush=True)
    H = {c: json.loads((OUT / "curves" / f"{c}__s0.json").read_text()) for c in args.configs}
    groups = [("Pretrained on open loop", [c for c in args.configs if not c.endswith("_cl")]),
              ("Pretrained on open loop + ReFIT closed loop", [c for c in args.configs if c.endswith("_cl")])]
    groups = [g for g in groups if g[1]]
    panels = [("train", "training loss (velocity MSE + clench BCE)"),
              ("same", "held-out velocity MSE: same day\n(11-17 16:07, last 2 blocks)"),
              ("open", "held-out velocity MSE: new day, open loop\n(11-18 18:56, 11-19 15:45; no fine-tune)"),
              ("closed", "held-out velocity MSE: new day, closed loop\nvs ReFIT labels (11-18 19:03, 19:16, 11-19 15:52)")]
    fig, axes = plt.subplots(len(groups), 4, figsize=(20, 4.8 * len(groups)), squeeze=False)
    smooth = lambda y: np.convolve(np.pad(y, 4, mode="edge"), np.ones(9) / 9, mode="valid")  # noqa: E731
    colors = {"cnn": ["#1f4e79", "#4a90c8"], "rnn": ["#b5402a", "#e07b39", "#d4a017", "#7a9a01", "#6b3fa0", "#a0522d",
                                                     "#2e8b57"]}
    for r, (title, cfgs) in enumerate(groups):
        ci = {"cnn": 0, "rnn": 0}
        style = {}
        for c in cfgs:
            k = CONFIGS[c][0]
            style[c] = dict(color=colors[k][ci[k] % len(colors[k])], lw=2.2 if k == "cnn" else 1.4,
                            ls="-" if k == "cnn" else "--")
            ci[k] += 1
        for j, (key, label) in enumerate(panels):
            ax = axes[r, j]
            ys = []
            for c in cfgs:
                y = np.array(H[c][key])
                x = np.arange(1, len(y) + 1)
                ax.plot(x, y, color=style[c]["color"], lw=0.6, alpha=0.25)
                ax.plot(x, smooth(y), label=c, **style[c])
                ys.append(smooth(y)[2:])
            ax.set_title(label, fontsize=10)
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            lo, hi = min(y.min() for y in ys), max(np.percentile(y, 95) for y in ys)
            ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        axes[r, 0].set_ylabel(title, fontsize=11)
        axes[r, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("CNN (solid) vs recurrent (dashed) decoders, pretraining, seed 0: thin = per epoch, thick = 9-epoch "
                 "mean; held-out MSE in the training label's standardized units", fontsize=12)
    fig.tight_layout()
    path = OUT / "figures" / "training_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


def _curve_job(cfg):
    return curve_job(cfg)


def _job(a):
    return run_job(*a)


def run(args):
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for c in args.configs for s in args.seeds]
    if args.workers <= 1:
        for j in jobs:
            print(run_job(*j), flush=True)
        return
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(_job, jobs):
            print(msg, flush=True)


# ================================================================ report

def report(args):
    rows = {}
    for f in sorted((OUT / "preds").glob("*.json")):
        r = json.loads(f.read_text())
        rows.setdefault(r["config"], []).append(r)
    order = [c for c in CONFIGS if c in rows]
    mean = lambda rs, path: float(np.nanmean([eval_path(r, path) for r in rs]))  # noqa: E731
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    live = {r: lk.closed_scores(load(r), load(r)["vdec"].astype(float)) for k in CALS for r in CAL_FOR[k]}
    L = ["# Recurrent decoders vs the causal CNN", "",
         "_Generated by `python analysis/rnn_decoder.py report`; protocol in the module docstring. Pretrained on "
         "subject0 open loop 2026-11-08 x2 and 2026-11-17 x2; tested on 2026-11-18 and 2026-11-19. Means over "
         "seeds._", ""]
    L += ["## Size and cost", "", "| config | seeds | parameters | live step ms (CPU, 2 threads) | train + tests s |",
          "|---|---|---|---|---|"]
    for c in order:
        rs = rows[c]
        L.append(f"| {c} | {len(rs)} | {rs[0]['params']} | {mean(rs, 'step_ms'):.2f} | {mean(rs, 'train_s'):.0f} |")
    for title, sec in (("Open loop, a new day without fine-tuning", "zero"),
                       ("Open loop, fine-tuned on the day's calibration (each block held out)", "ft_open")):
        L += ["", f"## {title} (2026-11-18 18:22 | 18:56 | 2026-11-19 15:45)", "",
              "| config | vx R² | vy R² | ±22.5° | ±45° | speed when still | delay ms | clench AUC |",
              "|---|---|---|---|---|---|---|---|"]
        for c in order:
            rs = rows[c]
            cell = lambda m, f: " \\| ".join(f(mean(rs, f"{sec}.{k}.{m}")) for k in CALS)  # noqa: E731
            L.append(f"| {c} | {cell('vx', lambda x: f'{x:.2f}')} | {cell('vy', lambda x: f'{x:.2f}')} | "
                     f"{cell('in22', pct)} | {cell('in45', pct)} | {cell('still', lambda x: f'{x:.3f}')} | "
                     f"{cell('delay_ms', lambda x: f'{x:.0f}')} | {cell('auc', lambda x: f'{x:.3f}')} |")
    runs = [r for k in CALS for r in CAL_FOR[k]]
    L += ["", "## Closed loop, offline decode after fine-tuning on the day's calibration", "",
          "Runs: " + ", ".join(CLOSED[r].split("/")[-1] for r in runs) + ". Scored against the direction from the "
          "cursor to the goal while the cursor is outside it; `live` is the decoder that ran (the d32 CNN at "
          "18:27, 19:03, 15:52 and 16:20, the old CNN at 19:16 and 16:30; fixed level at 16:20 and 16:30).", "",
          "| config | ±22.5° | ±45° | trials ok | toward goal |", "|---|---|---|---|---|"]
    for c in ["live"] + order:
        get = (lambda r, m: live[r][m]) if c == "live" else (lambda r, m: mean(rows[c], f"ft_closed.{r}.{m}"))
        cell = lambda m, f: " \\| ".join(f(get(r, m)) for r in runs)  # noqa: E731
        L.append(f"| {c} | {cell('cl_in22', pct)} | {cell('cl_in45', pct)} | {cell('cl_trials_ok', pct)} | "
                 f"{cell('toward', lambda x: f'{x:.2f}')} |")
    L += ["", "Averages over the closed-loop runs:", "", "| config | ±22.5° | ±45° | trials ok |", "|---|---|---|---|"]
    for c in ["live"] + order:
        get = (lambda r, m: live[r][m]) if c == "live" else (lambda r, m: mean(rows[c], f"ft_closed.{r}.{m}"))
        L.append(f"| {c} | " + " | ".join(pct(np.mean([get(r, m) for r in runs]))
                                          for m in ("cl_in22", "cl_in45", "cl_trials_ok")) + " |")
    L += ["", FINDINGS]
    (REPO / "analysis" / "RNN_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


FINDINGS = """## Findings (2026-11-20, 3 seeds)

- The recurrent decoders do not beat the CNN. On a new day without fine-tuning they generalize a little better in
  open loop (gru64 65-70% within ±45° vs 54-66% for cnn_d8), but after the daily fine-tune they are level or slightly
  worse in open loop, and on the closed-loop runs 4-6 points worse in direction (±22.5°), with fewer reach trials
  pointing at the right target and about half the CNN's speed toward the goal. Their decoded speed also lags the
  label by ~50 ms (CNN ~0 ms).
- Not the scripted open-loop timing: 1.6 s training crops (gru64_c32, memory limited to ~1 s) and time-warp
  augmentation (gru64_warp) do not close the gap.
- ReFIT-labelled closed-loop pretraining (2026-11-17 15:44 and 16:31, *_cl) helps both families by 3-4 points on the
  closed-loop runs; the CNNs then match the decoder that ran live (cnn_d32_cl 57% / 76% / 98%), the best GRU reaches
  52% / 72% / 86% (gru64_c32_cl).
- Cost: one GRU step is 0.05 ms against 0.3-0.5 ms for the CNN over its receptive field; both are negligible next to
  the 50 ms window.
- Deployable: `save` writes a checkpoint that biogui loads as RnnDecoder (one step per window, state carried);
  configs/center_out_8_closed_loop_rnn_subject0_fixed_level.json runs gru64_c32_cl fine-tuned on 2026-11-19 15:45
  (gain 1.3 for its lower speed). Worth a live run only as a comparison; the CNN remains the better decoder offline.
"""


def eval_path(r, path):
    for p in path.split("."):
        r = r[p]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "run", "report", "save", "curves"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--config", help="save: the config")
    ap.add_argument("--seed", type=int, default=0, help="save: the seed")
    ap.add_argument("--calibration", default="cal9", choices=CALS, help="save: the calibration to fine-tune on")
    ap.add_argument("--out", help="save: default models/<config>_<calibration>.pt")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    {"prep": lambda a: prep(), "run": run, "report": report, "save": save, "curves": curves}[args.cmd](args)


if __name__ == "__main__":
    main()
