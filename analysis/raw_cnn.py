"""
CNNs on the raw EMG, with a learned front end instead of the hand-made envelope features, compared with
the feature CNN on the same data, labels and evaluations as analysis/latent_kalman.py.

    python analysis/raw_cnn.py prep          # after analysis/latent_kalman.py prep (its caches give the labels)
    python analysis/raw_cnn.py run [--configs raw_hp raw_dc ...] [--seeds 0 1 2]
    python analysis/raw_cnn.py report

Feature CNN (baseline, `cnn` in analysis/latent_kalman.py): causal 20 Hz high-pass + 60 Hz notches ->
200 ms RMS every 50 ms -> START-screen scale -> 30 s running level -> log channel ratios + level (14) ->
temporal trunk (residual causal convs, dilations 1, 2, 4, 8; 31 windows) -> vx, vy, clench.

Raw CNN: the same trunk and heads, but the features are learned from the samples (13 channels, ~1994 Hz):
  raw samples -> causal Conv1d filter bank (nFilt filters, k1 taps) -> square -> causal depthwise smoothing
  (k2 taps, initialized as a 200 ms boxcar, learned) -> log(eps + .) -> taken at the same window ends as
  the feature CNN (every 50 ms) -> trunk -> vx, vy, clench.
Preprocessing, the only hand-made part:
  raw_dc   per channel, minus its median on the START screen; all channels / one global scale (median over
           channels of the START-screen SD); nothing else
  raw_hp   the live code's fixed causal 20 Hz high-pass + 60 Hz-harmonic notches first, then the same scale
Configs vary the front end (filters, kernel, rectifier); see CONFIGS.

Data, labels and windows: analysis/latent_kalman.py's caches (Data/latent_kalman/cache, from the live
feature code): train on subject0 2026-11-08 x2 and 2026-11-17 open loop, test on 2026-11-18 (open-loop
calibrations 18:22 and 18:56; closed-loop runs 18:27, 19:03, 19:16, windows matched to the logged decoder
outputs by headset time). Same scores, including "recalibrated" (the linear readout refitted on the day's
calibration). Headset gaps (~45 ms, a few per session) are not filled: samples are taken as recorded.
Writes Data/raw_cnn/{raw,preds} and analysis/RAW_CNN_RESULTS.md.
"""

from __future__ import annotations

import argparse
import csv
import glob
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
import analysis.latent_kalman as lk  # noqa: E402
from analysis.decoder_quickstart import CausalConv1d, pickDevice  # noqa: E402

OUT = REPO / "Data" / "raw_cnn"
DROP = [2, 6, 7]
KEEP = [c for c in range(16) if c not in DROP]
CROP = 128  # windows per training crop, as the feature CNN
EPOCHS = 150

CONFIGS = {
    "raw_hp": {"pre": "hp"},
    "raw_dc": {"pre": "dc"},
    "raw_hp_k16": {"pre": "hp", "k1": 16},
    "raw_hp_k128": {"pre": "hp", "k1": 128},
    "raw_hp_f64": {"pre": "hp", "nFilt": 64},
    "raw_hp_abs": {"pre": "hp", "rect": "abs"},
}


# ================================================================ data

def _filtered(emg, fs):
    from scipy.signal import sosfilt, sosfilt_zi
    from analysis.features import _filters
    sos = _filters(fs, 20.0, 60.0, 8)
    zi = np.einsum("sk,c->skc", sosfilt_zi(sos), emg[0])
    return sosfilt(sos, emg, axis=0, zi=zi)[0]


def _scaled(emg, start, pre, fs):
    """Per-session preprocessing: offset removal (dc) or fixed filters (hp), then one global START-screen scale."""
    emg = emg.astype(np.float64)
    if pre == "hp":
        emg = _filtered(emg, fs)
    else:
        emg = emg - np.median(emg[start], axis=0)
    scale = float(np.median(emg[start].std(0)))
    return (emg / scale).astype(np.float32)


def prep_open(key, pre):
    d = np.load(REPO / "Data" / "aligned" / f"{lk.OPEN[key]}_aligned.npz")
    c = lk.load(key)
    fs = float(json.loads(str(d["meta"]))["fs_estimated"])
    emg = _scaled(d["emg"][:, KEEP], d["kind"] == 1, pre, fs)
    ends = np.clip(np.searchsorted(d["t_task"], c["t"]), 0, len(emg) - 1)
    return emg, ends


def prep_closed(key, pre):
    """Raw samples of a closed-loop .bio and the sample index of each cached window (via the decoder log)."""
    from check_trigger_alignment import readBio
    folder = REPO / lk.CLOSED[key]
    rows = list(csv.DictReader(open(glob.glob(str(folder / "*_cursor_decoder_*.csv"))[0], newline="")))
    wall2ts = {float(r["t_wall"]): float(r["device_ts_us"]) for r in rows}
    c = lk.load(key)
    T = np.array([wall2ts[w] for w in c["wall"]])
    bio = readBio(glob.glob(str(folder / "*.bio"))[0])
    emg = bio["signals"]["emg"]["data"][:, KEEP]
    ts = bio["signals"]["ts"]["data"][:, 0].astype(np.float64)
    P = float(np.median(np.diff(ts)))
    sample_ts = np.repeat(ts, 5) + np.tile(np.arange(5), len(ts)) * P / 5
    ends = np.clip(np.searchsorted(sample_ts, T), 0, len(emg) - 1)
    fs = 5e6 / P
    start = (sample_ts < T[0]) & (sample_ts > T[0] - 10e6)  # the ~10 s before the first output: the START screen
    return _scaled(emg, start, pre, fs), ends


def prep(args):
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    for pre in ("hp", "dc"):
        for k in list(lk.OPEN) + list(lk.CLOSED):
            path = OUT / "raw" / f"{k}__{pre}.npz"
            if path.exists():
                continue
            emg, ends = prep_open(k, pre) if k in lk.OPEN else prep_closed(k, pre)
            np.savez(path, emg=emg, ends=ends)
            print(f"{k} {pre}: {emg.shape[0]} samples, {len(ends)} windows", flush=True)


def load_raw(key, pre):
    r = np.load(OUT / "raw" / f"{key}__{pre}.npz")
    return r["emg"], r["ends"]


# ================================================================ model

class RawCNN(nn.Module):
    def __init__(self, nCh, nFilt=32, k1=64, k2=400, rect="square", nHidden=32, kernel=3, dilations=lk.D8,
                 dropout=0.4):
        super().__init__()
        self.config = dict(nCh=nCh, nFilt=nFilt, k1=k1, k2=k2, rect=rect, nHidden=nHidden, kernel=kernel,
                           dilations=list(dilations), dropout=dropout)
        self.front = CausalConv1d(nCh, nFilt, k1)
        self.smooth = CausalConv1d(nFilt, nFilt, k2)
        self.smooth.groups = nFilt  # depthwise
        self.smooth.weight = nn.Parameter(torch.full((nFilt, 1, k2), 1.0 / k2))
        self.smooth.bias = nn.Parameter(torch.zeros(nFilt))
        self.rect = rect
        self.log_eps = nn.Parameter(torch.tensor(-4.0))
        self.inp = nn.Conv1d(nFilt, nHidden, 1)
        self.blocks = nn.ModuleList(nn.Sequential(CausalConv1d(nHidden, nHidden, kernel, d), nn.GELU(),
                                                  nn.Dropout(dropout)) for d in dilations)
        self.out = nn.Conv1d(nHidden, 3, 1)

    def frontend(self, x, ends):
        """x (B, C, N) raw samples, ends (B, T) sample indices of the window ends -> (B, nFilt, T) features."""
        y = self.front(x)
        y = y * y if self.rect == "square" else y.abs()
        y = nn.functional.conv1d(nn.functional.pad(y, (self.smooth.kernel_size[0] - 1, 0)), self.smooth.weight,
                                 self.smooth.bias, groups=y.shape[1])
        y = torch.log(nn.functional.softplus(y) + self.log_eps.exp())
        return torch.gather(y, 2, ends[:, None, :].expand(-1, y.shape[1], -1))

    def trunk(self, f):
        h = self.inp(f)
        for blk in self.blocks:
            h = h + blk(h)
        return h

    def forward(self, x, ends):
        h = self.trunk(self.frontend(x, ends))
        return h, self.out(h)


# ================================================================ training / decoding

def train_crops(sessions, g):
    """Random crops of CROP windows from every training block: raw segment + window ends inside it."""
    out = []
    for emg, ends, c in sessions:
        Y = c["V"]
        for b in np.unique(c["seg"]):
            w = np.nonzero(c["seg"] == b)[0]
            if len(w) < CROP:
                starts = [w[0]]
            else:
                off = int(torch.randint(CROP, (1,), generator=g))
                starts = list(range(w[0] + off - CROP if off else w[0], w[-1] - CROP + 2, CROP))
                starts = [max(s, w[0]) for s in starts]
            for s in starts:
                ww = np.arange(s, min(s + CROP, w[-1] + 1))
                out.append((emg, ends[ww], Y[ww], c["mv"][ww], c["yc"][ww]))
    return out


def batch(items, ctx):
    """Pad a list of crops to one tensor batch: raw (B, C, N), ends (B, T), labels, masks."""
    lens = [e[-1] - e[0] + 1 + ctx for _, e, *_ in items]
    N, T = max(lens), max(len(e) for _, e, *_ in items)
    X = np.zeros((len(items), len(KEEP), N), np.float32)
    E = np.zeros((len(items), T), np.int64)
    Y = np.zeros((len(items), 3, T), np.float32)
    M = np.zeros((len(items), 2, T), np.float32)
    for i, (emg, e, y, mv, yc) in enumerate(items):
        a = max(e[0] - ctx, 0)
        seg = emg[a:e[-1] + 1].T
        X[i, :, N - seg.shape[1]:] = seg
        shift = N - seg.shape[1] - a
        E[i, :len(e)] = e + shift
        E[i, len(e):] = E[i, len(e) - 1]
        Y[i, :2, :len(e)] = y.T
        Y[i, 2, :len(e)] = np.maximum(yc, 0)
        M[i, 0, :len(e)] = mv
        M[i, 1, :len(e)] = yc != -100
    t = lambda A: torch.from_numpy(A)  # noqa: E731
    return t(X), t(E), t(Y), t(M)


def train_model(cfg, seed, device):
    o = CONFIGS[cfg]
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    sessions = [(*load_raw(k, o["pre"]), lk.load(k)) for k in lk.TRAIN]
    Yall = np.vstack([c["V"][c["mv"].astype(bool)] for *_, c in sessions])
    ysd = torch.tensor(Yall.std(0) + 1e-8, dtype=torch.float32, device=device)
    yc = np.hstack([c["yc"] for *_, c in sessions])
    posWeight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    model = RawCNN(len(KEEP), nFilt=o.get("nFilt", 32), k1=o.get("k1", 64), rect=o.get("rect", "square")).to(device)
    ctx = model.config["k1"] + model.config["k2"]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    for ep in range(EPOCHS):
        model.train()
        crops = train_crops(sessions, g)
        for idx in torch.randperm(len(crops), generator=g).split(lk.BATCH):
            X, E, Y, M = (z.to(device) for z in batch([crops[i] for i in idx], ctx))
            _, out = model(X, E)
            Ys = Y.clone()
            Ys[:, :2] = Y[:, :2] / ysd[None, :, None]
            mv, mc = M[:, 0] > 0, M[:, 1] > 0
            loss = ((out[:, :2] - Ys[:, :2]) ** 2).mean(1)[mv].mean()
            if mc.any():
                loss = loss + nn.functional.binary_cross_entropy_with_logits(
                    out[:, 2], Ys[:, 2], pos_weight=torch.tensor(posWeight, device=device), reduction="none")[mc].mean() / posWeight
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model.cpu(), ysd.cpu().numpy()


def run_session(model, emg, ends):
    """One causal pass over a whole session: hidden layer h (T, nHidden) and velocity (T, 2) (standardized)."""
    with torch.no_grad():
        x = torch.from_numpy(emg.T[None].copy())
        e = torch.from_numpy(ends[None].astype(np.int64))
        h, out = model(x, e)
    return h[0].numpy().T.astype(np.float64), out[0, :2].numpy().T


def run(args):
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    device = pickDevice()
    for cfg in args.configs:
        pre = CONFIGS[cfg]["pre"]
        for seed in args.seeds:
            path = OUT / "preds" / f"{cfg}__s{seed}.json"
            if path.exists() and not args.force:
                continue
            t0 = time.time()
            model, ysd = train_model(cfg, seed, device)
            res = {"cfg": cfg, "seed": seed, "train_s": time.time() - t0, "device": str(device)}
            H = {}
            for k in lk.TEST_OPEN + lk.TEST_CLOSED:
                c = lk.load(k)
                h, v = run_session(model, *load_raw(k, pre))
                H[k] = h
                V = v * ysd
                res[k] = lk.open_scores(c, V, None) if k in lk.TEST_OPEN else lk.closed_scores(c, V)
            # recalibrated: the linear readout refitted on the day's calibration (as for the feature CNN)
            from sklearn.linear_model import RidgeCV
            from analysis.common import ALPHAS
            for cal, closed in lk.CAL_FOR.items():
                c = lk.load(cal)
                m = c["mv"].astype(bool)
                P = np.zeros((len(H[cal]), 2))
                for b in np.unique(c["seg"]):
                    tr, te = m & (c["seg"] != b), c["seg"] == b
                    P[te] = RidgeCV(alphas=ALPHAS).fit(H[cal][tr], c["V"][tr]).predict(H[cal][te])
                res[f"{cal}_recal"] = lk.open_scores(c, P, None)
                r = RidgeCV(alphas=ALPHAS).fit(H[cal][m], c["V"][m])
                for k in closed:
                    res[f"{k}_recal"] = lk.closed_scores(lk.load(k), r.predict(H[k]))
            path.write_text(json.dumps(res, indent=1))
            print(f"{cfg} seed {seed}: {res['train_s']:.0f} s on {device}; " + "; ".join(
                f"{k} vx {res[k]['vx']:.2f} vy {res[k]['vy']:.2f}" for k in lk.TEST_OPEN) + "; recal " + "; ".join(
                f"{k} vx {res[k + '_recal']['vx']:.2f} vy {res[k + '_recal']['vy']:.2f}" for k in lk.TEST_OPEN), flush=True)


def report(args):
    rows = {}
    for src in (OUT / "preds", lk.OUT / "preds"):
        for p in sorted(src.glob("*.json")):
            r = json.loads(p.read_text())
            if src == lk.OUT / "preds" and r["cfg"] not in ("cnn", "cnn_lkf"):
                continue
            name = r["cfg"] if src == OUT / "preds" else f"features: {r['cfg']}"
            rows.setdefault(name, []).append(r)

    def m(rs, k, f):
        v = [x[k][f] for x in rs if f in x.get(k, {})]
        return np.mean(v) if v else np.nan

    def cell(rs, keys, f, fmt):
        return " \\| ".join(fmt.format(m(rs, k, f)) for k in keys)

    lines = ["# CNNs on raw EMG vs the feature CNN", "",
             "_Generated by `python analysis/raw_cnn.py report`; see the module docstring. subject0, trained on "
             "2026-11-08 x2 + 2026-11-17 (open loop), tested on 2026-11-18; means over seeds._", "",
             "## New day, no recalibration", "",
             "| model | seeds | vx R² (18:22 \\| 18:56) | vy R² | ±45° | speed when still | closed ±45° (18:27 \\| 19:03 \\| 19:16) | trials ok |",
             "|---|---|---|---|---|---|---|---|"]
    for name, rs in rows.items():
        lines.append(f"| {name} | {len(rs)} | {cell(rs, lk.TEST_OPEN, 'vx', '{:.2f}')} | {cell(rs, lk.TEST_OPEN, 'vy', '{:.2f}')} | "
                     f"{cell(rs, lk.TEST_OPEN, 'in45', '{:.0%}')} | {cell(rs, lk.TEST_OPEN, 'still', '{:.3f}')} | "
                     f"{cell(rs, lk.TEST_CLOSED, 'cl_in45', '{:.0%}')} | {cell(rs, lk.TEST_CLOSED, 'cl_trials_ok', '{:.0%}')} |")
    lines += ["", "## Recalibrated on the day's calibration (linear readout refitted; feature cnn_lkf: Kalman C, d, Q refitted)", "",
              "| model | vx R² | vy R² | ±45° | speed when still | closed ±22.5° | closed ±45° | trials ok |", "|---|---|---|---|---|---|---|---|"]
    rk = [f"{k}_recal" for k in lk.TEST_OPEN]
    ck = [f"{k}_recal" for k in lk.TEST_CLOSED]
    for name, rs in rows.items():
        lines.append(f"| {name} | {cell(rs, rk, 'vx', '{:.2f}')} | {cell(rs, rk, 'vy', '{:.2f}')} | {cell(rs, rk, 'in45', '{:.0%}')} | "
                     f"{cell(rs, rk, 'still', '{:.3f}')} | {cell(rs, ck, 'cl_in22', '{:.0%}')} | {cell(rs, ck, 'cl_in45', '{:.0%}')} | "
                     f"{cell(rs, ck, 'cl_trials_ok', '{:.0%}')} |")
    out = REPO / "analysis" / "RAW_CNN_RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "run", "report"])
    ap.add_argument("--configs", nargs="*", default=["raw_hp", "raw_dc"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"prep": prep, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
