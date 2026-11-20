"""
Offline jaw-clench ("click") detection on a center_out_4 session with a clench phase (phase 7).

    python analysis/clench_detect.py Data/aligned/subject2_<stamp>_aligned.npz --drop-channels 2 6 7

Three causal detectors, each scored with leave-one-block-out (blocks of 8 trials):

- simple:   logistic regression on two numbers per window, mean log envelope of the ear
            channels (0-7) and of the neck channels (8-15)
- logistic: logistic regression on all kept channels, current window plus 3 previous
- CNN:      decoder_quickstart.py's causal CNN with a third output, a clench logit, trained
            jointly with (vx, vy): MSE on velocity over trial windows + BCE on clench over
            all labelled windows. Its velocity is compared with the plain 2-output CNN, to
            check the extra output does not hurt the cursor.

Features are the live ones (causal 200 ms RMS every 50 ms, log, divided by the running
level, as in decoder_quickstart.py). Nothing is normalized per channel: the envelopes share
one global scale and one running level, and every model standardizes its inputs with ONE
mean and ONE SD over all channels (decoder_quickstart.py's --shared-norm), so the channels
keep their relative amplitude.

Labels: the clench phase lasts 1.5 s but the clench itself is shorter (about 0.2-1.0 s
after the cue on subject2), so each clench is labelled by its EMG burst, found offline
from the zero-phase ear envelope (half-way between the second before the cue and the
peak; the burst ends once the envelope stays below that for 150 ms, so brief dips do not
split it). Phase-7 windows outside the burst are left unlabelled. Everything else
(rests, START, idle trials, movements, holds) is "no clench". Using offline information
for labels is fine: the detectors themselves only see past samples.

Clicks: a click fires once the probability has stayed above --threshold for --hold-ms
(default 100 ms, which filters out brief spikes from tongue movements and swallows), and
the detector re-arms only once it falls below threshold/2 for 3 windows (150 ms), so one
clench gives one click. The report also sweeps the threshold and the hold time.

A click is a hit if it lands between 500 ms before a burst's onset (the onset is the
half-amplitude point, so the rise starts earlier) and the burst's end; the first such
click per burst counts, any others are false. Latency is click time minus the burst onset. False clicks are reported per minute over the
held-out task time, with where they happened.

Writes report_clench.json, predictions_clench.npz and clench_traces.png to
Data/analysis/<subject>_<stamp>_clench/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.causal_check import velocity  # noqa: E402
from analysis.decoder_quickstart import (  # noqa: E402
    FINETUNE_LR, SEED, CausalConv1d, cutCrops, fitCnn, logInputs, pickDevice,
)
from analysis.features import KIND_TRIAL, compute_envelopes  # noqa: E402
from analysis.live_envelopes import live_envelopes  # noqa: E402
from analysis.velocity_models import HISTORY, scores, stack_history  # noqa: E402
from biogui.modules.center_out.click import DEFAULT_REARM_WINDOWS, ClickDetector  # noqa: E402

CLENCH_PHASE = 7
IGNORE = -1  # label value for unlabelled windows
REARM_WINDOWS = DEFAULT_REARM_WINDOWS
HIT_BEFORE_S = 0.5  # a click this long before the half-amplitude onset is still on the clench's rising edge
END_BELOW_S = 0.15  # a burst ends once the ear envelope stays below threshold this long


# ---------------------------------------------------------------- labels

def clenchBursts(aligned: str, dropChannels: list[int]) -> list[tuple[float, float, float]]:
    """
    One (cue time, burst onset, burst end) per clench phase, in t_task seconds, from the
    offline (zero-phase, centred 100 ms) mean ear envelope. Clench phases dropped for headset
    gaps (features.compute_envelopes' max_phase_drop) are skipped, as is any with no envelope
    above its baseline.
    """
    env = compute_envelopes(aligned, dropChannels, win_s=0.1, causal=False)
    ear = [i for i, c in enumerate(env.channels) if c < 8]
    E = np.log(env.rms[:, ear]).mean(1)
    t, ph = env.t_task, env.phase
    cues = np.nonzero((ph == CLENCH_PHASE) & (np.r_[0, ph[:-1]] != CLENCH_PHASE))[0]
    out = []
    for c in cues:
        if env.dropped[c]:
            continue
        pre = E[(t >= t[c] - 1.0) & (t < t[c])].mean()
        win = np.nonzero((t >= t[c] - 0.2) & (t <= t[c] + 1.5))[0]
        th = pre + 0.5 * (E[win].max() - pre)
        above = win[E[win] > th]
        if not np.isfinite(th) or not len(above):
            continue
        on = above[0]
        # the burst ends when the envelope has stayed below th for END_BELOW_S; brief dips inside a
        # clench (one or two windows) do not end it
        nBelow = int(round(END_BELOW_S / env.step_s))
        off, below = on, 0
        i = on + 1
        while i < len(E) and below < nBelow:
            if E[i] > th:
                off, below = i, 0
            else:
                below += 1
            i += 1
        out.append((float(t[c]), float(t[on]), float(t[off])))
    return out


def clenchLabels(env, bursts) -> np.ndarray:
    """
    Per causal window (its time is the window's end): 1 inside a burst, IGNORE in the rest
    of a clench phase, 0 elsewhere. A causal window counts as clench from one step after the
    onset (it then holds some clench) to 100 ms after the end (it still mostly does).
    """
    y = np.where(env.phase == CLENCH_PHASE, IGNORE, 0)
    for _, on, off in bursts:
        y[(env.t_task >= on + env.step_s) & (env.t_task <= off + 0.1)] = 1
    return y


# ---------------------------------------------------------------- clicks

def clicks(p: np.ndarray, thr: float, holdN: int = 0) -> np.ndarray:
    """
    Indices where a click fires, with the live rule (biogui/modules/center_out/click.py):
    once p has stayed above thr for holdN windows after the first one above (holdN =
    hold_ms / step), then re-arm once p has been below thr/2 for REARM_WINDOWS windows.
    """
    det = ClickDetector(thr, holdN, REARM_WINDOWS)
    return np.array([i for i, v in enumerate(p) if det.update(float(v))], dtype=int)


def where(env, i) -> str:
    """Name of what the session was doing at window i, for false clicks."""
    k, ph, tg = env.kind[i], env.phase[i], env.target[i]
    if k != KIND_TRIAL:
        return {1: "start", 3: "rest"}.get(int(k), "outside")
    if tg == 9:
        return "idle trial"
    return {1: "hold center", 2: "cue", 3: "move out", 4: "hold target", 5: "move back", 6: "hold end",
            7: "clench phase (outside burst)"}[int(ph)]


def eventScores(env, idx, p, bursts, thr, holdN=0) -> dict:
    """Click metrics over the windows idx (a held-out region, in time order) with probabilities p."""
    t = env.t_task[idx]
    c = clicks(p, thr, holdN)
    tc = t[c]
    mine = [b for b in bursts if t[0] <= b[1] <= t[-1]]
    used = np.zeros(len(c), bool)
    lat = []
    for _, on, off in mine:
        k = np.nonzero(~used & (tc >= on - HIT_BEFORE_S) & (tc <= off))[0]
        if len(k):
            used[k[0]] = True
            lat.append(tc[k[0]] - on)
    false = [where(env, idx[i]) for i in c[~used]]
    minutes = float(t[-1] - t[0]) / 60
    places = {}
    for f in false:
        places[f] = places.get(f, 0) + 1
    return {"threshold": thr, "bursts": len(mine), "hits": len(lat), "latencies_s": lat,
            "false_clicks": len(false), "false_where": places, "minutes": minutes}


def pooledScores(env, seg, blocks, P, bursts, thr, holdN) -> dict:
    """eventScores over every held-out block, pooled."""
    per = [eventScores(env, np.nonzero(seg == b)[0], P[seg == b], bursts, thr, holdN) for b in blocks]
    lat = [x for r in per for x in r["latencies_s"]]
    where_ = {}
    for r in per:
        for k, v in r["false_where"].items():
            where_[k] = where_.get(k, 0) + v
    false = sum(r["false_clicks"] for r in per)
    return {"threshold": thr, "hold_ms": None, "hits": len(lat), "bursts": sum(r["bursts"] for r in per),
            "false": false, "false_per_min": false / sum(r["minutes"] for r in per),
            "latency_ms_median": float(np.median(lat) * 1000) if lat else None,
            "latency_ms_p90": float(np.percentile(lat, 90) * 1000) if lat else None,
            "false_where": where_}


THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def bestThreshold(env, seg, blocks, P, bursts, holdN, thrs=THRESHOLDS) -> float:
    """Threshold with the most hits minus false clicks over the given blocks (ties: the higher one)."""
    def gain(t):
        r = pooledScores(env, seg, blocks, P, bursts, t, holdN)
        return r["hits"] - r["false"], t
    return max(thrs, key=gain)


def nestedThresholdScores(env, seg, blocks, P, bursts, holdN, thrs=THRESHOLDS) -> dict:
    """
    Click scores with the threshold chosen WITHOUT the block being scored: for each held-out
    block, the threshold is the best one (hits minus false clicks) over the other blocks'
    held-out probabilities, then that block is scored at it. Pooled over blocks.
    """
    per, chosen = [], []
    for b in blocks:
        t = bestThreshold(env, seg, [k for k in blocks if k != b], P, bursts, holdN, thrs)
        chosen.append(t)
        per.append(pooledScores(env, seg, [b], P, bursts, t, holdN))
    lat = []
    for b, t in zip(blocks, chosen):
        idx = np.nonzero(seg == b)[0]
        lat += eventScores(env, idx, P[idx], bursts, t, holdN)["latencies_s"]
    false = sum(r["false"] for r in per)
    minutes = sum(eventScores(env, np.nonzero(seg == b)[0], P[seg == b], bursts, 0.5, holdN)["minutes"] for b in blocks)
    where_ = {}
    for r in per:
        for k, v in r["false_where"].items():
            where_[k] = where_.get(k, 0) + v
    return {"threshold": "nested", "thresholds_chosen": chosen, "hits": sum(r["hits"] for r in per),
            "bursts": sum(r["bursts"] for r in per), "false": false, "false_per_min": false / minutes,
            "latency_ms_median": float(np.median(lat) * 1000) if lat else None,
            "latency_ms_p90": float(np.percentile(lat, 90) * 1000) if lat else None, "false_where": where_}


# ---------------------------------------------------------------- models

class ClenchCNN(nn.Module):
    """decoder_quickstart.CNN with three outputs: vx, vy (standardized) and a clench logit."""

    def __init__(self, nCh: int, nHidden: int = 32, kernel: int = 3, dilations=(1, 2, 4, 8), dropout: float = 0.4):
        super().__init__()
        self.config = dict(nCh=nCh, nHidden=nHidden, kernel=kernel, dilations=list(dilations), dropout=dropout)
        self.inp = nn.Conv1d(nCh, nHidden, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(CausalConv1d(nHidden, nHidden, kernel, d), nn.GELU(), nn.Dropout(dropout))
            for d in dilations
        )
        self.out = nn.Conv1d(nHidden, 3, 1)

    def forward(self, x):
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)


def sharedStats(train):
    """One input mean and SD over all channels and windows of the training sequences (no per-channel normalization)."""
    Xall = np.hstack([X for X, *_ in train])
    return np.full((Xall.shape[0], 1), Xall.mean()), np.full((Xall.shape[0], 1), Xall.std() + 1e-8)


def channelStats(train):
    """Per-input mean and SD (for ratio inputs, which carry no amplitude between channels to keep)."""
    Xall = np.hstack([X for X, *_ in train])
    return Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8


def inputStats(train, sharedNorm=True):
    return sharedStats(train) if sharedNorm else channelStats(train)


def _trainClench(model, train, mu, sd, ymu, ysd, epochs, crop, device, lr, clenchWeight):
    """
    Train model in place on train = [(X (C, T), Yv (2, T), mv (T,), yc (T,))]: MSE on standardized
    velocity over the mv windows + clenchWeight * BCE on clench over the labelled windows (positive
    windows weighted up to balance the rare clench).
    """
    yc = np.hstack([c for *_, c in train])
    posWeight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    toT = lambda A: torch.tensor(A, dtype=torch.float32, device=device)
    # pack velocity and clench into one (3, T) target and two masks so cutCrops pads them together
    seqs = [(toT((X - mu) / sd), toT(np.vstack([(Y - ymu) / ysd, np.maximum(c, 0)[None]])),
             toT(np.vstack([M, c != IGNORE]))) for X, Y, M, c in train]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posWeight, device=device), reduction="none")
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        model.train()
        crops = cutCrops(seqs, crop, g)
        for idx in torch.randperm(len(crops), generator=g).split(16):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))  # (B,C,T) (B,3,T) (B,2,T)
            opt.zero_grad()
            out = model(X)
            mv, mc = M[:, 0] > 0, M[:, 1] > 0
            loss = ((out[:, :2] - Y[:, :2]) ** 2).mean(1)[mv].mean()
            if mc.any():
                loss = loss + clenchWeight * bce(out[:, 2], Y[:, 2])[mc].mean() / posWeight
            loss.backward()
            opt.step()
    model.eval()


def predictClench(model, test, mu, sd, ymu, ysd, device="cpu"):
    """Per test sequence: velocity on its mv windows (nMv, 2) and clench probability on all its windows (T,)."""
    model.eval()
    res = []
    with torch.no_grad():
        for X, _, M, _ in test:
            o = model(torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)[None])[0].cpu().numpy()
            res.append((o[:2, M].T * ysd.T + ymu.T, 1 / (1 + np.exp(-o[2]))))
    return res


def fitClenchCnn(train, test, epochs, crop, device, clenchWeight, sharedNorm=True):
    """
    Train a new ClenchCNN. train/test: lists of (X (C, T), Yv (2, T), mv (T,) velocity-scored,
    yc (T,) clench label with IGNORE). Returns, per test sequence, velocity predictions on its mv
    windows and clench probabilities on all its windows, and (model, normalization stats).
    sharedNorm: one mean and SD over all inputs (default), else per input (ratio inputs).
    """
    torch.manual_seed(SEED)
    mu, sd = inputStats(train, sharedNorm)
    Yall = np.hstack([Y[:, M] for _, Y, M, _ in train])
    ymu, ysd = Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8
    model = ClenchCNN(mu.shape[0]).to(device)
    _trainClench(model, train, mu, sd, ymu, ysd, epochs, crop, device, 1e-3, clenchWeight)
    res = predictClench(model, test, mu, sd, ymu, ysd, device)
    return res, (model, {"mu": mu[:, 0], "sd": sd[:, 0], "ymu": ymu[:, 0], "ysd": ysd[:, 0]})


def loadClenchModel(checkpoint, device="cpu"):
    """A ClenchCNN with a checkpoint's weights, in eval mode."""
    model = ClenchCNN(**checkpoint["cnn_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def finetuneClenchCnn(checkpoint, train, test, epochs, crop, device, lr=FINETUNE_LR, clenchWeight=1.0):
    """
    Fine-tune a saved clench CNN (a --save-model checkpoint dict) on new sequences, e.g. a short
    calibration from another day: inputs re-standardized with ONE mean and SD from the new data
    (shared over channels, as in training), outputs keep the checkpoint's velocity scale, all
    weights trained with a smaller step. Same return as fitClenchCnn.
    """
    torch.manual_seed(SEED)
    model = loadClenchModel(checkpoint, device)
    mu, sd = inputStats(train, checkpoint["features"].get("shared_norm", True))
    ymu = np.asarray(checkpoint["ymu"], dtype=np.float64)[:, None]
    ysd = np.asarray(checkpoint["ysd"], dtype=np.float64)[:, None]
    _trainClench(model, train, mu, sd, ymu, ysd, epochs, crop, device, lr, clenchWeight)
    res = predictClench(model, test, mu, sd, ymu, ysd, device)
    return res, (model, {"mu": mu[:, 0], "sd": sd[:, 0], "ymu": ymu[:, 0], "ysd": ysd[:, 0]})


def clenchSequences(aligned, dropChannels, lag_ms, features=None):
    """
    Everything the clench CNN trains on, from an aligned session. features: a checkpoint's feature
    settings (filters, running-level time constant), for fine-tuning; default the training ones.
    Windows in phases dropped for headset gaps (env.dropped) get no labels: yc IGNORE, not in mv.
    Every window belongs to the block of 8 trials of the next trial (as decoder_quickstart.
    blockSequences); the last block absorbs leftover trials (65 = 8 x 8 + 1). Returns a dict with
    env, L (log inputs), bursts, yc (clench labels), Yv (velocity labels), mv (trial windows),
    seg (block of each window), blocks and seqs {block: (X, Yv, mv, yc)}.
    """
    f = features or {}
    if f.get("source", "live") == "live":  # the live decoder's own feature code (analysis/live_envelopes.py)
        env = live_envelopes(aligned, dropChannels, win_s=f.get("win_s", 0.2), step_s=f.get("step_s", 0.05),
                             highpass_hz=f.get("highpass_hz", 20.0), n_harmonics=f.get("n_harmonics", 8),
                             lowpass_hz=f.get("lowpass_hz"), level_tau_s=f.get("running_level_tau_s", 30.0),
                             ratios=f.get("ratios", False), level_input=f.get("level_input", False),
                             bands=f.get("bands", []), td_features=f.get("td_features", []),
                             fixed_level=f.get("fixed_level"))
    else:
        env = compute_envelopes(aligned, dropChannels, win_s=f.get("win_s", 0.2), step_s=f.get("step_s", 0.05),
                                causal=True, highpass_hz=f.get("highpass_hz", 20.0),
                                n_harmonics=f.get("n_harmonics", 8), lowpass_hz=f.get("lowpass_hz"))
    if f.get("bands") or f.get("td_features"):  # extra live features: take the live inputs as they are
        L = env.x
    else:
        L = logInputs(env, f.get("ratios", False), f.get("running_level_tau_s", 30.0), f.get("level_input", False))
    bursts = clenchBursts(aligned, dropChannels)
    yc = clenchLabels(env, bursts)
    yc[env.dropped] = IGNORE
    Yv = velocity(env, lag_ms / 1000)[:, :2]
    tIdx = np.nonzero(env.trial > 0)[0]
    nBlocks = max(1, int(env.trial.max()) // 8)
    seg = np.minimum(env.block[tIdx[np.minimum(np.searchsorted(tIdx, np.arange(len(L))), len(tIdx) - 1)]],
                     nBlocks - 1)
    mv = (env.kind == KIND_TRIAL) & ~env.dropped
    blocks = list(range(nBlocks))
    seqs = {b: (L[seg == b].T, Yv[seg == b].T, mv[seg == b], yc[seg == b]) for b in blocks}
    return {"env": env, "L": L, "bursts": bursts, "yc": yc, "Yv": Yv, "mv": mv, "seg": seg, "blocks": blocks,
            "seqs": seqs}


def fitLogistic(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(), Xtr.std() + 1e-8  # one mean and SD over all inputs: no per-channel normalization
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    clf.fit((Xtr - mu) / sd, ytr)
    return clf.predict_proba((Xte - mu) / sd)[:, 1]


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aligned")
    p.add_argument("--drop-channels", type=int, nargs="*", default=[])
    p.add_argument("--lag-ms", type=int, default=250, help="velocity label lag, as in decoder_quickstart.py")
    p.add_argument("--cnn-epochs", type=int, default=200)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--clench-weight", type=float, default=1.0, help="weight of the clench loss vs velocity")
    p.add_argument("--threshold", type=float,
                   help="fixed click threshold for the headline numbers. Default: chosen without the scored "
                        "block (nestedThresholdScores); the saved model gets the best threshold over all "
                        "held-out predictions")
    p.add_argument("--features", choices=["live", "offline"], default="live",
                   help="live: built by the live decoder's code (default); offline: features.compute_envelopes")
    p.add_argument("--hold-ms", type=float, default=100,
                   help="the probability must stay above the threshold this long before a click fires "
                        "(0 = fire on the first window above); filters out brief spikes")
    p.add_argument("--no-velocity-baseline", action="store_true", help="skip the plain 2-output CNN")
    p.add_argument("--level-ratios", action="store_true",
                   help="CNN inputs: each channel's log envelope minus the mean over channels (channel ratios), "
                        "plus that mean as one more input (overall loudness), each input standardized on its "
                        "own; default: the log envelopes with one shared mean and SD")
    p.add_argument("--extra", nargs="*", default=[], metavar="ALIGNED",
                   help="more aligned sessions (same channels, with the clench phase) added to the CNNs' "
                        "training in every fold and in --save-model; only the first session is scored")
    p.add_argument("--out")
    p.add_argument("--save-model", metavar="PATH",
                   help="after scoring, train the clench CNN on all blocks and save a checkpoint (.pt) here; it "
                        "loads as a live decoder (velocity + clicks) like decoder_quickstart.py's checkpoints")
    args = p.parse_args()

    device = pickDevice()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    feat = {"ratios": args.level_ratios, "level_input": args.level_ratios, "source": args.features}
    sharedNorm = not args.level_ratios
    data = clenchSequences(args.aligned, args.drop_channels, args.lag_ms, feat)
    env, L, bursts, yc, Yv, mv, seg, blocks, seqs = (data[k] for k in (
        "env", "L", "bursts", "yc", "Yv", "mv", "seg", "blocks", "seqs"))
    nBlocks = len(blocks)
    extra = []
    for path in args.extra:
        e = clenchSequences(path, args.drop_channels, args.lag_ms, feat)
        if e["env"].channels != env.channels:
            sys.exit(f"{path}: channels {e['env'].channels} differ from {env.channels}")
        extra += list(e["seqs"].values())
        print(f"  + {Path(path).name}: {len(e['seqs'])} blocks, {len(e['bursts'])} clenches (training only)")

    ear = [i for i, c in enumerate(env.channels) if c < 8]
    neck = [i for i, c in enumerate(env.channels) if c >= 8]
    feats = {"simple": np.column_stack([L[:, ear].mean(1), L[:, neck].mean(1)]),
             "logistic": stack_history(L, HISTORY)}

    names = ["simple", "logistic", "CNN"]
    prob = {n: np.full(len(L), np.nan) for n in names}
    vel = {n: np.full(Yv.shape, np.nan) for n in ("CNN+clench", "CNN")}
    for b in blocks:
        tr, te = seg != b, seg == b
        lab = tr & (yc != IGNORE)
        for n, F in feats.items():
            prob[n][te] = fitLogistic(F[lab], yc[lab], F[te])
        [(vPred, cProb)], _ = fitClenchCnn([seqs[k] for k in blocks if k != b] + extra, [seqs[b]], args.cnn_epochs,
                                           args.crop, device, args.clench_weight, sharedNorm)
        prob["CNN"][te] = cProb
        vel["CNN+clench"][te & mv] = vPred
        if not args.no_velocity_baseline:
            (v2,), _, _ = fitCnn([s[:3] for k, s in seqs.items() if k != b] + [s[:3] for s in extra],
                                 [seqs[b][:3]], args.cnn_epochs, args.crop, device, sharedNorm=sharedNorm)
            vel["CNN"][te & mv] = v2
        print(f"  fold block {b + 1} done", flush=True)

    # ---- report
    lab = yc != IGNORE
    thrs = THRESHOLDS
    holds = [0, 50, 100, 150, 200, 300]
    toN = lambda ms: int(round(ms / 1000 / env.step_s))
    holdN = toN(args.hold_ms)
    # Threshold for the plot, the hold sweep and the saved model: fixed, or the best over all held-out predictions
    thr = args.threshold if args.threshold is not None else bestThreshold(env, seg, blocks, prob["CNN"], bursts, holdN)
    report = {"session": args.aligned, "channels": env.channels, "n_bursts": len(bursts),
              "burst_onset_after_cue_ms": float(np.median([on - c for c, on, _ in bursts]) * 1000),
              "burst_length_ms": float(np.median([off - on for _, on, off in bursts]) * 1000),
              "threshold": args.threshold if args.threshold is not None else "nested",
              "deploy_threshold": thr, "hold_ms": args.hold_ms, "features": args.features, "detectors": {},
              "velocity": {}}
    print(f"\ndevice {device}; {len(bursts)} clench bursts, onset {report['burst_onset_after_cue_ms']:.0f} ms after "
          f"the cue, length {report['burst_length_ms']:.0f} ms (medians)")
    print(f"\nclick detection, threshold {args.threshold or 'chosen without the scored block'}, hold {args.hold_ms} ms "
          f"(all {nBlocks} blocks held out in turn):")
    print(f"  {'model':9s} {'AUC':>6s} {'hits':>7s} {'latency':>8s} {'p90':>6s} {'false':>6s} {'false/min':>9s}")
    for n in names:
        auc = float(roc_auc_score(yc[lab], prob[n][lab]))
        h = (pooledScores(env, seg, blocks, prob[n], bursts, args.threshold, holdN) if args.threshold is not None
             else nestedThresholdScores(env, seg, blocks, prob[n], bursts, holdN))
        byThr = {t: pooledScores(env, seg, blocks, prob[n], bursts, t, holdN) for t in thrs}
        byHold = {ms: pooledScores(env, seg, blocks, prob[n], bursts, thr, toN(ms)) for ms in holds}
        report["detectors"][n] = {"auc": auc, "headline": h, "by_threshold": byThr, "by_hold_ms": byHold}
        print(f"  {n:9s} {auc:6.3f} {h['hits']:3d}/{h['bursts']:<3d} {h['latency_ms_median'] or float('nan'):6.0f}ms "
              f"{h['latency_ms_p90'] or float('nan'):4.0f}ms {h['false']:6d} {h['false_per_min']:9.2f}")
    print(f"\n  false clicks by place:")
    for n in names:
        print(f"  {n:9s} {report['detectors'][n]['headline']['false_where']}")
    print(f"\n  threshold sweep at hold {args.hold_ms} ms (hits / false per min):")
    print("  " + " " * 9 + "".join(f"{t:>14}" for t in thrs))
    for n in names:
        ev = report["detectors"][n]["by_threshold"]
        print(f"  {n:9s}" + "".join(f"{ev[t]['hits']:>6d} / {ev[t]['false_per_min']:5.2f}" for t in thrs))
    print(f"\n  hold sweep at threshold {thr} (hits / false per min / median latency ms):")
    print("  " + " " * 9 + "".join(f"{str(ms) + ' ms':>20}" for ms in holds))
    for n in names:
        ev = report["detectors"][n]["by_hold_ms"]
        print(f"  {n:9s}" + "".join(
            f"{ev[ms]['hits']:>6d} / {ev[ms]['false_per_min']:5.2f} / {ev[ms]['latency_ms_median'] or float('nan'):4.0f}"
            for ms in holds))

    mt = mv & ~np.isnan(vel["CNN+clench"][:, 0])
    print("\nvelocity (held-out, trial windows):")
    for n, P in vel.items():
        if np.isnan(P[mt]).any():
            continue
        s = scores(Yv[mt], P[mt], env.trial[mt])
        report["velocity"][n] = s
        print(f"  {n:11s} vx {s['vx']:.3f}  vy {s['vy']:.3f}  speed {s['speed']:.3f}  "
              f"dir<45° {100 * s['direction_within_45deg_moving']:.0f}%")

    meta = json.loads(str(np.load(args.aligned)["meta"]))
    outDir = args.out or str(REPO / "Data" / "analysis" / f"{meta['subject']}_{meta['stamp']}_clench")
    os.makedirs(outDir, exist_ok=True)
    with open(os.path.join(outDir, "report_clench.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=str)
    np.savez(os.path.join(outDir, "predictions_clench.npz"), t_task=env.t_task, kind=env.kind, trial=env.trial,
             target=env.target, phase=env.phase, block=seg, clench_label=yc, bursts=np.array(bursts),
             y_vel=Yv, **{f"prob_{n}": v for n, v in prob.items()},
             **{f"vel_{n.replace('+', '_')}": v for n, v in vel.items()})
    plotTraces(outDir, env, L, seg, prob, bursts, thr, holdN)
    print(f"\n  wrote {outDir}")

    if args.save_model:
        _, (model, stats) = fitClenchCnn(list(seqs.values()) + extra, [], args.cnn_epochs, args.crop, device,
                                         args.clench_weight, sharedNorm)
        commit = os.popen(f"git -C {REPO} rev-parse --short HEAD").read().strip()
        os.makedirs(os.path.dirname(os.path.abspath(args.save_model)), exist_ok=True)
        torch.save({
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "cnn_config": model.config,
            "outputs": ["vx", "vy", "clench"],
            **{k: torch.tensor(v, dtype=torch.float32) for k, v in stats.items()},  # tensors: loads with weights_only
            "features": {"drop_channels": args.drop_channels, "channels": env.channels, "win_s": env.win_s,
                         "step_s": env.step_s, "causal": True, "running_level_tau_s": 30.0, "log": True,
                         "highpass_hz": 20.0, "lowpass_hz": None, "notch_hz": 60.0, "n_harmonics": 8,
                         "ratios": args.level_ratios, "level_input": args.level_ratios, "source": args.features,
                         "shared_norm": sharedNorm, "start_scale": env.scale, "fs": env.fs},
            "labels": {"kind": "planned cursor velocity (vx, vy) and clench (EMG burst)", "lag_ms": args.lag_ms},
            "clench": {"threshold": thr, "hold_ms": args.hold_ms, "rearm_windows": REARM_WINDOWS},
            "training": {"session": f"{meta['subject']}_{meta['stamp']}", "blocks": [b + 1 for b in blocks],
                         "extra_sessions": [Path(x).name for x in args.extra],
                         "epochs": args.cnn_epochs, "crop": args.crop, "seed": SEED, "git_commit": commit,
                         # plain Python types only, so the checkpoint loads with weights_only=True
                         "cv_scores": json.loads(json.dumps({"clicks": report["detectors"]["CNN"]["headline"],
                                                             "velocity": report["velocity"].get("CNN+clench")},
                                                            default=float))},
        }, args.save_model)
        print(f"  saved clench CNN checkpoint (trained on all {nBlocks} blocks) to {args.save_model}")


def plotTraces(outDir, env, L, seg, prob, bursts, thr, holdN=0):
    """
    One held-out block. Top: the model inputs, log envelope of every kept channel on one
    shared colour scale. Below: each detector's clench probability (0-1), the bursts
    shaded, clicks marked.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = 3
    idx = np.nonzero(seg == b)[0]
    t = env.t_task[idx]
    fig, axes = plt.subplots(len(prob) + 1, 1, figsize=(14, 2.2 * len(prob) + 3.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.6] + [1] * len(prob)})
    ax = axes[0]
    img = L[idx].T
    lo, hi = np.percentile(img, [1, 99.5])
    # first row (ear channel 0) at the top, so ear sits above neck
    ax.imshow(img, aspect="auto", origin="upper", cmap="magma", vmin=lo, vmax=hi, interpolation="nearest",
              extent=(t[0], t[-1], img.shape[0] - 0.5, -0.5))
    names = [str(c) for c in env.channels] + ["level"] * (img.shape[0] - len(env.channels))
    ax.set_yticks(range(img.shape[0]), names, fontsize=7)
    nEar = sum(c < 8 for c in env.channels)
    ax.axhline(nEar - 0.5, color="w", lw=1)
    ax.set_ylabel("channel\n(ear above line,\nneck below)")
    ax.set_title(f"held-out block {b + 1}. Top: log envelopes, all channels, one shared scale. Below: clench "
                 f"probability per detector; orange = clench burst, blue = tongue moving, red ▼ = click")
    for ax, (n, P) in zip(axes[1:], prob.items()):
        for _, on, off in bursts:
            if t[0] <= on <= t[-1]:
                ax.axvspan(on, off, color="tab:orange", alpha=0.25, lw=0)
        mvIdx = (env.phase[idx] == 3) | (env.phase[idx] == 5)
        ax.fill_between(t, 0, 1, where=mvIdx, color="tab:blue", alpha=0.08, lw=0, step="mid")
        ax.plot(t, P[idx], color="k", lw=1)
        c = clicks(P[idx], thr, holdN)
        ax.plot(t[c], np.full(len(c), 1.05), "v", color="tab:red", ms=7)
        ax.axhline(thr, color="tab:red", lw=0.6, ls="--")
        ax.set_ylim(-0.05, 1.15)
        ax.set_ylabel(f"{n}\nP(clench)")
    axes[-1].set_xlabel("task time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(outDir, "clench_traces.png"), dpi=110)


if __name__ == "__main__":
    main()
