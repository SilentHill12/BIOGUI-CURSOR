"""
Features, decoders and channel sets compared on ONE protocol (subject0).

    python final_presentation/scripts/models.py prep      # caches (new-day sessions, channel subsets)
    python final_presentation/scripts/models.py run [--configs ...] [--seeds 0 1 2] [--device mps|cpu]
    python final_presentation/scripts/models.py report    # results/models_*.json + figures

Data (the live decoder's features, analysis/live_envelopes.py, via analysis/eight_target.py's caches):
- target session: subject0 2026-11-17 16:07, open loop, 8 targets, 64 trials = 8 blocks of 8
- extra training data for every model: the two 2026-11-08 open-loop sessions (4 targets, same mapping)
Labels: planned cursor velocity, lag chosen by ridge inside the training blocks (300 ms here);
clench: the EMG burst of each clench (analysis/clench_detect).

Three tests, the same for every model:
1. same day: each block of 8 trials held out in turn, the model trained on the other 7 blocks + the
   extras (no information from the held-out block, including the lag and the input normalization)
2. closed-loop replay: a model trained on all 8 blocks + extras decodes the EMG recorded during the
   8-target closed-loop run that followed (2026-11-17 16:31, whose live decoder was trained on the same
   data), scored against the direction from the cursor to its goal while moving (eight_target.score_cl8)
3. new day, no recalibration: the same model decodes the next days' 8-target calibrations
   (2026-11-18 18:56, 2026-11-19 15:45, 32 trials each), scored on their moving windows

Metrics: R^2 of vx, vy (mean of the two); direction within 22.5 deg / 45 deg of the true movement
direction on moving windows (speed above 20% of its peak); reach trials whose mean decoded direction
points at the right target; clench AUC and clicks with the live rule (threshold 0.8, 100 ms hold).

Configs
  feature sets (CNN): cnn_logrms (log RMS / running level), cnn (channel ratios + loudness, deployed),
                      cnn_ll (+ line length)
  decoders (ratios + loudness): ridge (current + 3 previous windows), kalman (rectified-velocity
                      Kalman filter on the features, memory 0.2 s, analysis/kalman.py), mlp (2 x 32,
                      current + 3 previous windows), cnn, cnn_d32 (receptive field ~6 s), gru (64 units),
                      cnn_lkf (the cnn's hidden layer through a Kalman filter, fitted on the same data)
  channels (CNN, ratios + loudness): cnn_ear (earbud only), cnn_neck (neckband only)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))
sys.path.insert(0, str(S.REPO / "analysis"))
sys.path.insert(0, str(S.REPO / "tools"))
import eight_target as E  # noqa: E402

PREDS = S.RES / "preds"
NEWDAY = {"d18": "subject0_2026-11-18_18-56-20", "d19": "subject0_2026-11-19_15-45-33"}
E.OPEN.update(NEWDAY)
EXTRA = ["ol4a", "ol4b"]
EAR = [0, 1, 3, 4, 5]
NECK = [8, 9, 10, 11, 12, 13, 14, 15]
CHANNEL_SETS = {"ear": [c for c in range(16) if c not in EAR], "neck": [c for c in range(16) if c not in NECK]}
HIST = 3
THR, HOLD_N = 0.8, 2

# name: (kind, feature cache, model kwargs)
CONFIGS = {
    "cnn_logrms": ("cnn", "noratios", {"dilations": E.D8}),
    "cnn": ("cnn", "base", {"dilations": E.D8}),  # also writes cnn_lkf
    "cnn_ll": ("cnn", "td_ll", {"dilations": E.D8}),
    "cnn_d32": ("cnn", "base", {"dilations": E.D32}),
    "ridge": ("ridge", "base", {}),
    "kalman": ("kalman", "base", {}),
    "mlp": ("mlp", "base", {}),
    "gru": ("gru", "base", {"nHidden": 64}),
    "cnn_ear": ("cnn", "ear", {"dilations": E.D8}),
    "cnn_neck": ("cnn", "neck", {"dilations": E.D8}),
}
DETERMINISTIC = {"ridge", "kalman"}


# ================================================================ prep

def prep_channels(key: str, name: str, drop: list[int]) -> str:
    """Live inputs (ratios + loudness) of an open-loop source from a channel subset, on its base windows."""
    from analysis.live_envelopes import live_envelopes

    base = np.load(E.OUT / "cache" / f"{key}.npz")
    env = live_envelopes(str(S.REPO / "Data" / "aligned" / f"{E.OPEN[key]}_aligned.npz"), drop, ratios=True,
                         level_input=True)
    assert len(env.t_task) == len(base["t"])
    np.savez_compressed(E.OUT / "cache" / f"{key}__{name}.npz", X=env.x.astype(np.float32))
    return f"{key} {name}: {env.x.shape}"


def prep() -> None:
    for k in NEWDAY:
        print(E.prep_open(k), flush=True)
        for f in ("noratios", "td_ll"):
            print(E.prep_feat(k, f), flush=True)
    for name, drop in CHANNEL_SETS.items():
        for k in ["ol8"] + EXTRA + list(NEWDAY):
            print(prep_channels(k, name, drop), flush=True)


# ================================================================ models

def flat(seqs, hist):
    from velocity_models import stack_history

    X = np.vstack([stack_history(x.T, hist)[m] for x, y, m, c in seqs])
    Y = np.vstack([y.T[m] for x, y, m, c in seqs])
    return X, Y


class Ridge:
    def fit(self, seqs, seed, device):
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X, Y = flat(seqs, HIST)
        self.m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(X, Y)
        return self

    def predict(self, X):
        from velocity_models import stack_history
        return self.m.predict(stack_history(X, HIST)), None


class Mlp(Ridge):
    def fit(self, seqs, seed, device):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from velocity_models import mlp

        X, Y = flat(seqs, HIST)
        self.ys = Y.std(0) + 1e-8
        self.m = make_pipeline(StandardScaler(), mlp(1e-3, seed)).fit(X, Y / self.ys)
        return self

    def predict(self, X):
        from velocity_models import stack_history
        return self.m.predict(stack_history(X, HIST)) * self.ys, None


def kalmanRun(params, Z):
    from biogui.modules.center_out.decoder import _KalmanFilter

    f = _KalmanFilter(params)
    return np.array([f.step(z) for z in Z])


class Kalman:
    def fit(self, seqs, seed, device):
        from kalman import fit_kalman

        X, Y = flat(seqs, 0)
        self.p = fit_kalman(X, Y, tau_s=0.2, dt=0.05)
        return self

    def predict(self, X):
        return kalmanRun(self.p, X), None


class Cnn:
    def __init__(self, kw):
        self.kw = kw

    def fit(self, seqs, seed, device):
        self.device = device
        self.model, self.stats = E.train(seqs, self.kw, seed, device)
        # latent Kalman on the trained trunk, fitted on the same training windows
        H = [self.hidden(x.T) for x, *_ in seqs]
        from kalman import fit_kalman

        Z = np.vstack([h[m] for h, (x, y, m, c) in zip(H, seqs)])
        V = np.vstack([y.T[m] for x, y, m, c in seqs])
        self.lkf = fit_kalman(Z, V, tau_s=0.2, dt=0.05)
        return self

    def hidden(self, X):
        import torch

        mu, sd, _, _ = self.stats
        x = torch.tensor(((X.T - mu) / sd)[None], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            h = self.model.inp(x)
            for blk in self.model.blocks:
                h = h + blk(h)
        return h[0].cpu().numpy().T.astype(np.float64)

    def predict(self, X):
        v, pc = E.predict(self.model, self.stats, X.T.astype(np.float64), self.device)
        return v, pc

    def predictLkf(self, X):
        return kalmanRun(self.lkf, self.hidden(X))


class Gru:
    def __init__(self, kw):
        self.kw = kw

    def fit(self, seqs, seed, device):
        import torch
        import rnn_decoder as R
        from analysis.recurrent import RecurrentDecoder

        torch.manual_seed(seed)
        mu, sd = R.input_stats(seqs)
        Yall = np.hstack([y[:, m] for x, y, m, c in seqs])
        self.stats = (mu, sd, Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8)
        self.model = RecurrentDecoder(seqs[0][0].shape[0], **self.kw)
        R.fit(self.model, seqs, self.stats, R.EPOCHS, R.LR, seed, True)
        return self

    def predict(self, X):
        import rnn_decoder as R
        return R.predict(self.model, self.stats, X.astype(np.float64))


def make(cfg):
    kind, _, kw = CONFIGS[cfg]
    return {"ridge": Ridge, "mlp": Mlp, "kalman": Kalman}[kind]() if kind in ("ridge", "mlp", "kalman") else \
        (Cnn(kw) if kind == "cnn" else Gru(kw))


# ================================================================ jobs

def run_job(cfg: str, seed: int, device) -> str:
    out = PREDS / f"{cfg}__s{seed}.npz"
    if out.exists():
        return f"{out.name}: exists"
    t0 = time.time()
    feat = CONFIGS[cfg][1]
    ol8 = E._load("ol8", feat)
    extra = []
    for k in EXTRA:
        c = E._load(k, feat)
        extra += E._openSeqs(c, int(c["lag"]))
    nB = int(ol8["seg"].max()) + 1
    n = len(ol8["t"])
    res = {"pred": np.full((n, 2), np.nan), "clench": np.full(n, np.nan), "y": np.full((n, 2), np.nan)}
    if cfg == "cnn":
        res["pred_lkf"] = np.full((n, 2), np.nan)
    for b in range(nB):
        lag = int(ol8["fold_lags"][b])
        tr = E._openSeqs(ol8, lag, [x for x in range(nB) if x != b])
        te = ol8["seg"] == b
        m = make(cfg).fit(tr + extra, seed, device)
        v, pc = m.predict(ol8["X"][te].astype(np.float64))
        res["pred"][te] = v
        if pc is not None:
            res["clench"][te] = pc
        if cfg == "cnn":
            res["pred_lkf"][te] = m.predictLkf(ol8["X"][te].astype(np.float64))
        res["y"][te] = ol8["Y"][list(ol8["lag_grid"]).index(lag)][te]
    # trained on everything: closed-loop replay and new days
    m = make(cfg).fit(E._openSeqs(ol8, int(ol8["lag"])) + extra, seed, device)
    targets = list(NEWDAY) + ([] if feat in CHANNEL_SETS else ["cl8"])
    for k in targets:
        c = E._load(k, feat)
        v, pc = m.predict(c["X"].astype(np.float64))
        res[f"{k}_pred"] = v
        if pc is not None:
            res[f"{k}_clench"] = pc
        if cfg == "cnn":
            res[f"{k}_pred_lkf"] = m.predictLkf(c["X"].astype(np.float64))
    PREDS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v, dtype=np.float32) for k, v in res.items()})
    return f"{out.name}: {time.time() - t0:.0f} s"


# ================================================================ scoring

def direction(Y, P, m):
    sp = np.hypot(Y[:, 0], Y[:, 1])
    mov = m & (sp > 0.2 * np.nanmax(sp[m])) & np.isfinite(P[:, 0])
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[mov, 1], P[mov, 0]) -
                                                     np.arctan2(Y[mov, 1], Y[mov, 0]))))))
    return float(np.mean(ang < 22.5)), float(np.mean(ang < 45))


def r2(Y, P, m):
    m = m & np.isfinite(P[:, 0])
    return float(np.mean([1 - np.sum((Y[m, i] - P[m, i]) ** 2) / np.sum((Y[m, i] - Y[m, i].mean()) ** 2)
                          for i in (0, 1)]))


def clickScore(c, p):
    """Clench AUC on labelled windows, and clicks: hit = first click from 0.5 s before a burst to its end."""
    from sklearn.metrics import roc_auc_score
    from analysis.clench_detect import IGNORE, clicks

    lab = (c["yc"] != IGNORE) & np.isfinite(p)
    auc = float(roc_auc_score(c["yc"][lab], p[lab]))
    t, yc = c["t"], c["yc"] == 1
    d = np.diff(np.r_[0, yc.astype(int), 0])
    bursts = list(zip(t[np.nonzero(d == 1)[0]], t[np.nonzero(d == -1)[0] - 1]))
    hits = false = 0
    minutes = 0.0
    for b in np.unique(c["seg"]):
        idx = np.nonzero(c["seg"] == b)[0]
        tc = t[idx[clicks(p[idx], THR, HOLD_N)]]
        used = np.zeros(len(tc), bool)
        for on, off in bursts:
            if not t[idx[0]] <= on <= t[idx[-1]]:
                continue
            k = np.nonzero(~used & (tc >= on - 0.5) & (tc <= off))[0]
            if len(k):
                used[k[0]] = True
                hits += 1
        false += int((~used).sum())
        minutes += (t[idx[-1]] - t[idx[0]]) / 60
    return {"auc": auc, "hits": hits, "bursts": len(bursts), "false_per_min": false / minutes}


def scoreRun(cfg, f, key="pred"):
    feat = CONFIGS[cfg][1]
    ol8 = E._load("ol8", feat)
    P, Y = f[key].astype(np.float64), f["y"].astype(np.float64)
    m = ol8["mv"]
    lags = [int(x) for x in ol8["fold_lags"]]
    s = E.score_ol8(ol8, P, Y, lags)
    out = {"same_r2": float((s["vx"] + s["vy"]) / 2), "same_in22": s["in22"], "same_in45": s["in45"],
           "same_trials_ok": s["trials_ok"], "same_diag_in22": s["diag_in22"]}
    if key == "pred" and np.isfinite(f["clench"]).any():
        out.update({f"click_{k}": v for k, v in clickScore(ol8, f["clench"].astype(np.float64)).items()})
    suffix = key[len("pred"):]
    for k in NEWDAY:
        if f"{k}_pred{suffix}" not in f.files:
            continue
        c = E._load(k, feat)
        Yk = c["Y"][list(c["lag_grid"]).index(int(c["lag"]))].astype(np.float64)
        Pk = f[f"{k}_pred{suffix}"].astype(np.float64)
        out[f"{k}_in22"], out[f"{k}_in45"] = direction(Yk, Pk, c["mv"])
        out[f"{k}_r2"] = r2(Yk, Pk, c["mv"])
    if f"cl8_pred{suffix}" in f.files:
        cs = E.score_cl8(E._load("cl8", feat), f[f"cl8_pred{suffix}"].astype(np.float64))
        out.update(cs)
    nd = [out[f"{k}_in22"] for k in NEWDAY if f"{k}_in22" in out]
    if nd:
        out["newday_in22"] = float(np.mean(nd))
        out["newday_r2"] = float(np.mean([out[f"{k}_r2"] for k in NEWDAY]))
    return out


def summarize() -> dict:
    rows = {}
    for cfg in CONFIGS:
        files = sorted(glob.glob(str(PREDS / f"{cfg}__s*.npz")))
        for name, key in ((cfg, "pred"), ("cnn_lkf", "pred_lkf")) if cfg == "cnn" else ((cfg, "pred"),):
            per = [scoreRun(cfg, np.load(x), key) for x in files]
            if not per:
                continue
            keys = per[0].keys()
            rows[name] = {"seeds": len(per), "mean": {k: float(np.mean([p[k] for p in per])) for k in keys},
                          "sd": {k: float(np.std([p[k] for p in per])) for k in keys},
                          "per_seed": per}
    return rows


# ================================================================ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    r = sub.add_parser("run")
    r.add_argument("--configs", nargs="*", default=list(CONFIGS))
    r.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    r.add_argument("--device", default="mps")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep()
    elif a.cmd == "run":
        import torch

        torch.set_num_threads(4)
        dev = torch.device(a.device)
        for cfg in a.configs:
            for s in ([0] if cfg in DETERMINISTIC else a.seeds):
                print(run_job(cfg, s, dev if CONFIGS[cfg][0] == "cnn" else torch.device("cpu")), flush=True)
    else:
        rows = summarize()
        S.RES.mkdir(parents=True, exist_ok=True)
        (S.RES / "models_summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        cols = ["same_r2", "same_in22", "same_trials_ok", "cl_in22", "cl_trials_ok", "newday_in22", "click_auc",
                "click_hits", "click_false_per_min"]
        print(f"{'config':10s} " + " ".join(f"{c:>14s}" for c in cols))
        for k, v in rows.items():
            print(f"{k:10s} " + " ".join(f"{v['mean'].get(c, float('nan')):14.3f}" for c in cols))


if __name__ == "__main__":
    main()
