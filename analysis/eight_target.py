"""
subject0 8-target decoder search: what to train on, and which CNN, for the best 8-target control.

    python analysis/eight_target.py prep
    python analysis/eight_target.py run --gpus 5 6 --workers-per-gpu 6 [--configs ...]
    python analysis/eight_target.py report

Target session: subject0/2026-11-17_16-07-15 (open loop, 8 targets, 8 blocks of 8 trials).
Each block is held out in turn; the model trains on the other 7 blocks plus the extra
sessions of its training set (all their windows). Only sessions with the current target
mapping (2026-11-08 onward) are used; 2026-10-29 has a different mapping and is left out.

Sources (all features from the live decoder's code, analysis/live_envelopes.py; channels 2,
6, 7 dropped; channel ratios + level input, per-input normalization, as deployed):
  ol8   2026-11-17_16-07-15  open loop, 8 targets  (the target session)
  ol4a  2026-11-08_16-16-10  open loop, 4 targets
  ol4b  2026-11-08_16-35-47  open loop, 4 targets
  cal4  2026-11-17_15-08-37  open-loop calibration, 4 targets, 16 trials
  cl4   subject0_closed_loop/2026-11-17_15-44-42  closed loop, 4 targets
  cl8   subject0_closed_loop/2026-11-17_16-31-37  closed loop, 8 targets

Open-loop labels: planned cursor velocity at window time - lag, lag chosen per session (ridge,
blocks of the session; for ol8 per fold on its training blocks, which all gave 300 ms).
Closed-loop labels (ReFIT-style intention): during reach / move back, the logged decoder
speed pointed from the cursor to the goal (target, or centre), zero once the cursor is
within 0.12 of it; zero in the holds, cue, clench and rest. Windows are matched to the
decoder log by headset timestamp, and to the cursor log by wall time.

Scores, on ol8's held-out blocks: R² vx/vy, moving windows within ±22.5° / ±45° (all,
diagonals), reach trials whose mean decoded direction over the lagged move-out is nearest
the right target, and the closed-loop replay of analysis/benchmark.py (no dead zone).
Self-paced check: a model trained on all 8 ol8 blocks + its extras (cl8 never included)
decodes cl8, scored against the direction from cursor to goal while the cursor is outside
the goal (reach and move back), next to the decoder that actually ran (logged outputs).
A model that learned the scripted timing of the open-loop sessions should lose here.

Writes Data/eight_target/{cache,preds,report}.

SEARCH_SUBJECT=subject2 runs the same search for subject2 (4 targets only), in
Data/subject2_search/. The role names stay: "ol8" is the target open-loop session
(subject2/2026-11-09_18-29-27, 65 trials incl. 13 idle, 8 blocks) and "cl8" the held-out
closed-loop session (subject2_closed_loop/2026-11-17_09-57-57, the latest). Extras: the
three 16-trial calibrations (cal_a/b/c) and the two 2026-11-11 closed-loop runs (cl_a/b).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
SUBJECT = os.environ.get("SEARCH_SUBJECT", "subject0")
OUT = REPO / "Data" / ("eight_target" if SUBJECT == "subject0" else f"{SUBJECT}_search")
PREDS = Path(os.environ.get("EIGHT_TARGET_PREDS", OUT / "preds"))
DROP = [2, 6, 7]
LAGS = list(range(150, 901, 50))
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, CROP, BATCH = int(os.environ.get("EIGHT_TARGET_EPOCHS", 200)), 128, 16
TOL = 0.12
OPEN = {"ol8": "subject0_2026-11-17_16-07-15", "ol4a": "subject0_2026-11-08_16-16-10",
        "ol4b": "subject0_2026-11-08_16-35-47", "cal4": "subject0_2026-11-17_15-08-37"}
CLOSED = {"cl4": "sessions/subject0_closed_loop/2026-11-17_15-44-42",
          "cl8": "sessions/subject0_closed_loop/2026-11-17_16-31-37"}
if SUBJECT == "subject2":
    OPEN = {"ol8": "subject2_2026-11-09_18-29-27", "cal_a": "subject2_2026-11-11_16-10-49",
            "cal_b": "subject2_2026-11-11_16-16-35", "cal_c": "subject2_2026-11-17_09-53-46"}
    CLOSED = {"cl_a": "sessions/subject2_closed_loop/2026-11-11_16-22-09",
              "cl_b": "sessions/subject2_closed_loop/2026-11-11_16-25-57",
              "cl8": "sessions/subject2_closed_loop/2026-11-17_09-57-57"}
# Featurizations (overrides of the deployed one: 0.2 s RMS windows every 0.05 s, 20 Hz high-pass, running level
# 30 s, channel ratios + level input). Labels, lags and windows stay those of the deployed featurization.
FEATS = {
    "base": {},
    "win0.1": {"win_s": 0.1}, "win0.3": {"win_s": 0.3}, "win0.4": {"win_s": 0.4},
    "hp10": {"highpass_hz": 10.0}, "hp40": {"highpass_hz": 40.0}, "lp450": {"lowpass_hz": 450.0},
    "noratios": {"ratios": False, "level_input": False}, "nolevel": {"level_input": False},
    "tau10": {"level_tau_s": 10.0}, "tau120": {"level_tau_s": 120.0},
    "bands2": {"bands": [[20, 100], [100, 500]]}, "bands3": {"bands": [[20, 80], [80, 200], [200, 500]]},
    # classic time-domain set, on top of RMS: one at a time, then all (energy repeats RMS after the log)
    "td_mav": {"td_features": ["mav"]}, "td_ll": {"td_features": ["ll"]}, "td_zc": {"td_features": ["zc"]},
    "td_all": {"td_features": ["mav", "zc", "ll", "energy"]},
}
BASE_SPEC = {"win_s": 0.2, "step_s": 0.05, "highpass_hz": 20.0, "lowpass_hz": None, "notch_hz": 60.0,
             "n_harmonics": 8, "level_tau_s": 30.0, "ratios": True, "level_input": True, "bands": [],
             "td_features": []}
FEAT_TSET = ["ol4a", "ol4b", "cal4", "cl4"]

# name: (extra training sources, model kwargs, options)
D8, D16, D32 = (1, 2, 4, 8), (1, 2, 4, 8, 16), (1, 2, 4, 8, 16, 32)
CONFIGS = {}
for arch, dil in (("d8", D8), ("d16", D16), ("d32", D32)):
    for tset, extra in (("ol8only", []), ("ol", ["ol4a", "ol4b"]), ("ol+cal", ["ol4a", "ol4b", "cal4"]),
                        ("ol+cal+cl4", ["ol4a", "ol4b", "cal4", "cl4"])):
        CONFIGS[f"{arch}_{tset}"] = (extra, {"dilations": dil}, {})
for arch, dil in (("d8", D8), ("d16", D16), ("d32", D32)):
    CONFIGS[f"{arch}_ol+cal_aug"] = (["ol4a", "ol4b", "cal4"], {"dilations": dil}, {"aug": 0.3})
    CONFIGS[f"{arch}_ol+cal_lag300"] = (["ol4a", "ol4b", "cal4"], {"dilations": dil}, {"lag": 300})
    CONFIGS[f"{arch}_ol+cal_h64"] = (["ol4a", "ol4b", "cal4"], {"dilations": dil, "nHidden": 64}, {})
    CONFIGS[f"{arch}_all"] = (["ol4a", "ol4b", "cal4", "cl4", "cl8"], {"dilations": dil}, {})
for arch, dil in (("d8", D8), ("d32", D32)):
    for feat in FEATS:
        if feat != "base":
            CONFIGS[f"{arch}_ol+cal+cl4_f-{feat}"] = (FEAT_TSET, {"dilations": dil}, {"feat": feat})
# line length without closed-loop training data (the old model's data, with and without the 11-17 calibration)
CONFIGS["d8_ol_f-td_ll"] = (["ol4a", "ol4b"], {"dilations": D8}, {"feat": "td_ll"})
CONFIGS["d8_ol+cal_f-td_ll"] = (["ol4a", "ol4b", "cal4"], {"dilations": D8}, {"feat": "td_ll"})
if SUBJECT == "subject2":
    CAL, CL = ["cal_a", "cal_b", "cal_c"], ["cl_a", "cl_b"]
    FEAT_TSET = CAL + CL
    CONFIGS = {}
    for arch, dil in (("d8", D8), ("d16", D16), ("d32", D32)):
        for tset, extra in (("ol8only", []), ("ol+cal", CAL), ("ol+cal+cl", CAL + CL)):
            CONFIGS[f"{arch}_{tset}"] = (extra, {"dilations": dil}, {})
    for tset, extra in (("ol+cal", CAL), ("ol+cal+cl", CAL + CL)):
        CONFIGS[f"d32_{tset}_h64"] = (extra, {"dilations": D32, "nHidden": 64}, {})
        CONFIGS[f"d32_{tset}_f-td_ll"] = (extra, {"dilations": D32}, {"feat": "td_ll"})
    CONFIGS["d8_ol+cal+cl_f-td_ll"] = (CAL + CL, {"dilations": D8}, {"feat": "td_ll"})


# ================================================================ prep

def _segments(trial):
    tIdx = np.nonzero(trial > 0)[0]
    nBlocks = max(1, int(trial.max()) // 8)
    block = np.where(trial > 0, (trial - 1) // 8, -1)
    seg = block[tIdx[np.minimum(np.searchsorted(tIdx, np.arange(len(trial))), len(tIdx) - 1)]]
    return np.minimum(seg, nBlocks - 1)


def prep_open(key: str) -> str:
    from analysis.clench_detect import IGNORE, clenchBursts, clenchLabels
    from analysis.decoder_quickstart import logInputs
    from analysis.features import KIND_TRIAL
    from analysis.live_envelopes import live_envelopes
    from analysis.protocol import choose_lag, lag_labels
    from analysis.velocity_models import HISTORY, stack_history

    name = OPEN[key]
    aligned = str(REPO / "Data" / "aligned" / f"{name}_aligned.npz")
    env = live_envelopes(aligned, DROP, ratios=True, level_input=True)
    X = logInputs(env, ratios=True, level=True)
    seg = _segments(env.trial)
    Ys = lag_labels(env, LAGS)
    mv = (env.kind == KIND_TRIAL) & ~env.dropped
    yc = clenchLabels(env, clenchBursts(aligned, DROP))
    yc[env.dropped] = IGNORE
    Xh = stack_history(X.astype(np.float64), HISTORY)[mv]
    groups = seg[mv] if seg.max() >= 2 else (env.trial[mv] - 1) // 4
    lag, table = choose_lag(Xh, {k: v[mv] for k, v in Ys.items()}, groups, np.ones(mv.sum(), bool))
    foldLags = []
    if key == "ol8":
        for b in range(seg.max() + 1):
            foldLags.append(choose_lag(Xh, {k: v[mv] for k, v in Ys.items()}, seg[mv], seg[mv] != b)[0])
    d = np.load(aligned)
    idx = np.clip(np.searchsorted(d["t_task"], env.t_task), 0, len(d["t_task"]) - 1)
    session = json.load(open(glob.glob(str(REPO / "sessions" / SUBJECT / name.split("_", 1)[1] / "*_cursor_session_*.json"))[0]))
    np.savez_compressed(
        OUT / "cache" / f"{key}.npz", X=X.astype(np.float32), Y=np.stack(list(Ys.values())).astype(np.float32),
        lag_grid=np.array(LAGS), lag=lag, fold_lags=np.array(foldLags), mv=mv, yc=yc, seg=seg, t=env.t_task,
        kind=env.kind, trial=env.trial, target=env.target, phase=env.phase, tx=d["target_x"][idx], ty=d["target_y"][idx],
        target_positions=np.array(list(session["targetPositions"].values()), dtype=float),
        hold_target_ms=session["config"]["phases_ms"]["holdTarget"], closed=False)
    return f"{key} {name}: lag {lag} ms (fold lags {foldLags}), {mv.sum()} labelled windows, blocks {seg.max() + 1}"


def prep_feat(key: str, feat: str) -> str:
    """Inputs of one featurization for a source, on the windows of its base cache (labels come from there)."""
    spec = {**BASE_SPEC, **FEATS[feat]}
    base = np.load(OUT / "cache" / f"{key}.npz")
    if key in OPEN:
        from analysis.live_envelopes import live_envelopes
        aligned = str(REPO / "Data" / "aligned" / f"{OPEN[key]}_aligned.npz")
        env = live_envelopes(aligned, DROP, win_s=spec["win_s"], highpass_hz=spec["highpass_hz"],
                             lowpass_hz=spec["lowpass_hz"], level_tau_s=spec["level_tau_s"], ratios=spec["ratios"],
                             level_input=spec["level_input"], bands=spec["bands"], td_features=spec["td_features"])
        if len(env.t_task) != len(base["t"]) or np.abs(env.t_task - base["t"]).max() > 1e-6:
            raise RuntimeError(f"{key}/{feat}: windows differ from the base cache")
        X = env.x
    else:
        X, _ = _closedInputs(REPO / CLOSED[key], spec)
        if len(X) != len(base["X"]):
            raise RuntimeError(f"{key}/{feat}: {len(X)} windows, base {len(base['X'])}")
    np.savez_compressed(OUT / "cache" / f"{key}__{feat}.npz", X=X.astype(np.float32))
    return f"{key} {feat}: {X.shape}"


def _closedInputs(folder, override=None):
    """Live inputs of a closed-loop recording, on the windows the decoder logged (matched by headset time)."""
    from align_session import findSessionFiles
    from check_trigger_alignment import readBio
    from train_placeholder_decoder import packets
    from biogui.modules.center_out.live_features import LiveFeatures

    session = json.load(open(glob.glob(str(folder / "*_cursor_session_*.json"))[0]))
    decTs = np.array(_readCsv(glob.glob(str(folder / "*_cursor_decoder_*.csv"))[0])["device_ts_us"], float)
    f = session["decoder"]["features"]
    keep = session["decoder"]["channels"]
    assert keep == [c for c in range(16) if c not in DROP], keep
    spec = {"fs": f["fs"], "win_s": f["win_s"], "step_s": f["step_s"], "highpass_hz": f["highpass_hz"],
            "lowpass_hz": f["lowpass_hz"], "notch_hz": f["notch_hz"], "n_harmonics": f["n_harmonics"],
            "level_tau_s": f["level_tau_s"], "log_inputs": True, "ratios": True, "level_input": True}
    spec.update(override or {})
    live = LiveFeatures(keep, spec)
    X, T = [], []
    for emg, ts, _ in packets(readBio(findSessionFiles(str(folder))[2])):
        if float(ts[-1, 0]) + 2507 >= decTs[0]:  # calibrate just before the first logged output, as live
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                X.append(w.x)
                T.append(w.device_ts_us)
    X, T = np.array(X), np.array(T)
    j = np.clip(np.searchsorted(decTs, T), 1, len(decTs) - 1)
    j = np.where(np.abs(decTs[j - 1] - T) < np.abs(decTs[j] - T), j - 1, j)  # nearest logged window
    ok = np.abs(decTs[j] - T) < 1000
    return X[ok], j[ok]


def _readCsv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: [r[k] for r in rows] for k in rows[0]}


def prep_closed(key: str) -> str:
    from analysis.clench_detect import IGNORE

    folder = REPO / CLOSED[key]
    session = json.load(open(glob.glob(str(folder / "*_cursor_session_*.json"))[0]))
    dec = _readCsv(glob.glob(str(folder / "*_cursor_decoder_*.csv"))[0])
    log = _readCsv(glob.glob(str(folder / "*_cursor_log_*.csv"))[0])
    decTs = np.array(dec["device_ts_us"], float)
    decWall = np.array(dec["t_wall"], float)
    decV = np.column_stack([np.array(dec["decoded_vx"], float), np.array(dec["decoded_vy"], float)])
    X, j = _closedInputs(folder)
    matched = len(np.unique(j)) / len(decTs)
    wall = decWall[j]
    vdec = decV[j]
    # cursor state at each window (last frame at or before the window's wall time)
    fw = np.array(log["t_wall"], float)
    k = np.clip(np.searchsorted(fw, wall, side="right") - 1, 0, len(fw) - 1)
    num = lambda c: np.array([float(v) if v not in ("", None) else np.nan for v in log[c]])  # noqa: E731
    seg_ = np.array(log["segment"])[k]
    trial = np.where(seg_ == "trial", num("trial")[k], 0).astype(int)
    phase = np.where(seg_ == "trial", num("phase")[k], 0).astype(int)
    target = np.where(seg_ == "trial", num("target")[k], 0).astype(int)
    cx, cy, tx, ty = (num(c)[k] for c in ("cursor_x", "cursor_y", "target_x", "target_y"))
    goal = np.full((len(k), 2), np.nan)
    goal[phase == 3] = np.column_stack([tx, ty])[phase == 3]
    goal[phase == 5] = 0.0
    toGoal = goal - np.column_stack([cx, cy])
    dist = np.hypot(toGoal[:, 0], toGoal[:, 1])
    moving = np.isin(phase, (3, 5)) & (dist > TOL)
    Y = np.zeros((len(k), 2))
    speed = np.hypot(vdec[:, 0], vdec[:, 1])
    Y[moving] = toGoal[moving] / dist[moving, None] * speed[moving, None]
    mv = seg_ != "start"
    yc = np.full(len(k), IGNORE, dtype=np.int64)
    seg = _segments(trial) if trial.max() > 0 else np.zeros(len(k), int)
    np.savez_compressed(OUT / "cache" / f"{key}.npz", X=X.astype(np.float32), Yrefit=Y.astype(np.float32), mv=mv, yc=yc,
                        seg=seg, trial=trial, phase=phase, target=target, cursor=np.column_stack([cx, cy]),
                        to_goal=toGoal, moving=moving, vdec=vdec, wall=wall, closed=True,
                        target_positions=np.array(list(session["targetPositions"].values()), dtype=float))
    return (f"{key}: {len(X)} windows, {100 * matched:.1f}% of the {len(decTs)} logged decoder windows matched, "
            f"{moving.sum()} moving toward a goal, {int(trial.max())} trials")


# ================================================================ training

def _model(nIn, kw):
    from analysis.clench_detect import ClenchCNN
    return ClenchCNN(nIn, **kw)


def train(seqs, kw, seed, device, aug=0.0):
    """seqs: [(X (C,T), Y (2,T), mv (T,), yc (T,))]. As clench_detect._trainClench, with a seed and optional
    augmentation (per crop, a random offset per input of SD `aug`, standardized units). Returns model + stats."""
    import torch
    from torch import nn
    from analysis.clench_detect import IGNORE
    from analysis.decoder_quickstart import cutCrops

    torch.manual_seed(seed)
    Xall = np.hstack([X for X, *_ in seqs])
    mu, sd = Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8
    Yall = np.hstack([Y[:, M] for _, Y, M, _ in seqs])
    ymu, ysd = Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8
    yc = np.hstack([c for *_, c in seqs])
    posWeight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    toT = lambda A: torch.tensor(A, dtype=torch.float32, device=device)  # noqa: E731
    data = [(toT((X - mu) / sd), toT(np.vstack([(Y - ymu) / ysd, np.maximum(c, 0)[None]])),
             toT(np.vstack([M, c != IGNORE]))) for X, Y, M, c in seqs]
    model = _model(Xall.shape[0], kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posWeight, device=device), reduction="none")
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        crops = cutCrops(data, CROP, g)
        for idx in torch.randperm(len(crops), generator=g).split(BATCH):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))
            if aug:
                X = X + aug * torch.randn(X.shape[0], X.shape[1], 1, device=device)
            opt.zero_grad()
            out = model(X)
            mvm, mc = M[:, 0] > 0, M[:, 1] > 0
            loss = ((out[:, :2] - Y[:, :2]) ** 2).mean(1)[mvm].mean()
            if mc.any():
                loss = loss + bce(out[:, 2], Y[:, 2])[mc].mean() / posWeight
            loss.backward()
            opt.step()
    model.eval()
    return model, (mu, sd, ymu, ysd)


def predict(model, stats, X, device):
    import torch
    mu, sd, ymu, ysd = stats
    with torch.no_grad():
        o = model(torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)[None])[0].cpu().numpy()
    return o[:2].T * ysd.T + ymu.T, 1 / (1 + np.exp(-o[2]))


def _load(key, feat="base"):
    c = dict(np.load(OUT / "cache" / f"{key}.npz"))
    if feat != "base":
        c["X"] = np.load(OUT / "cache" / f"{key}__{feat}.npz")["X"]
    return c


def _openSeqs(c, lagMs, blocks=None):
    li = list(c["lag_grid"]).index(int(lagMs))
    Y = c["Y"][li]
    out = []
    for b in range(int(c["seg"].max()) + 1):
        if blocks is not None and b not in blocks:
            continue
        s = c["seg"] == b
        out.append((c["X"][s].T.astype(np.float64), Y[s].T.astype(np.float64), c["mv"][s], c["yc"][s]))
    return out


def _closedSeqs(c):
    return [(c["X"][c["seg"] == b].T.astype(np.float64), c["Yrefit"][c["seg"] == b].T.astype(np.float64),
             c["mv"][c["seg"] == b], c["yc"][c["seg"] == b]) for b in range(int(c["seg"].max()) + 1)]


def run_job(cfg: str, seed: int, device) -> str:
    out = PREDS / f"{cfg}__s{seed}.npz"
    if out.exists():
        return f"{out.name}: exists"
    t0 = time.time()
    extra, kw, opt = CONFIGS[cfg]
    feat = opt.get("feat", "base")
    ol8 = _load("ol8", feat)
    caches = {k: _load(k, feat) for k in extra}
    extraSeqs = []
    for k, c in caches.items():
        extraSeqs += _closedSeqs(c) if bool(c["closed"]) else _openSeqs(c, opt.get("lag", int(c["lag"])))
    nB = int(ol8["seg"].max()) + 1
    P = np.full((len(ol8["t"]), 2), np.nan)
    Pc = np.full(len(ol8["t"]), np.nan)
    Yt = np.full((len(ol8["t"]), 2), np.nan)
    for b in range(nB):
        lag = opt.get("lag", int(ol8["fold_lags"][b]))
        tr = _openSeqs(ol8, lag, [x for x in range(nB) if x != b])
        te = ol8["seg"] == b
        model, stats = train(tr + extraSeqs, kw, seed, device, opt.get("aug", 0.0))
        P[te], Pc[te] = predict(model, stats, ol8["X"][te].T.astype(np.float64), device)
        Yt[te] = ol8["Y"][list(ol8["lag_grid"]).index(lag)][te]
    res = dict(pred=P.astype(np.float32), clench=Pc.astype(np.float32), y=Yt.astype(np.float32))
    if "cl8" not in extra:  # self-paced check on the closed-loop 8-target session
        lag = opt.get("lag", int(ol8["lag"]))
        model, stats = train(_openSeqs(ol8, lag) + extraSeqs, kw, seed, device, opt.get("aug", 0.0))
        cl8 = _load("cl8", feat)
        v, pc = predict(model, stats, cl8["X"].T.astype(np.float64), device)
        res.update(cl8_pred=v.astype(np.float32), cl8_clench=pc.astype(np.float32))
    np.savez_compressed(out, **res)
    return f"{out.name}: {time.time() - t0:.0f} s"


# ================================================================ scoring

DIAG = (2, 4, 6, 8)


def score_ol8(c, P, Y, lags):
    from analysis.benchmark import replay
    from analysis.velocity_models import scores

    m = c["mv"] & np.isfinite(P[:, 0])
    s = scores(Y[m], P[m], c["trial"][m])
    sp = np.hypot(Y[:, 0], Y[:, 1])
    moving = m & (sp > 0.2 * np.nanmax(sp[m]))
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[:, 1], P[:, 0]) - np.arctan2(Y[:, 1], Y[:, 0]))))))
    diag = np.isin(c["target"], DIAG)
    s["in22"] = float(np.mean(ang[moving] < 22.5))
    s["in45"] = float(np.mean(ang[moving] < 45))
    s["diag_in22"] = float(np.mean(ang[moving & diag] < 22.5)) if len(c["target_positions"]) == 8 else float("nan")
    s["card_in22"] = float(np.mean(ang[moving & ~diag] < 22.5))
    # reach trials: mean decoded velocity over the move-out phase shifted by the lag -> nearest target
    tp = c["target_positions"]
    ok = []
    for tr in np.unique(c["trial"][c["trial"] > 0]):
        w = np.nonzero((c["trial"] == tr) & (c["phase"] == 3))[0]
        if not len(w) or not 1 <= int(c["target"][w[0]]) <= len(tp):  # idle trials have no target
            continue
        lag = lags[c["seg"][w[0]]] / 1000
        ww = (c["t"] >= c["t"][w[0]] + lag) & (c["t"] <= c["t"][w[-1]] + lag)
        mvec = P[ww].mean(0)
        ok.append(int(np.argmax(tp @ mvec)) == int(np.argmin(np.hypot(*(tp - [c["tx"][w[0]], c["ty"][w[0]]]).T))))
    s["trials_ok"] = float(np.mean(ok))
    # closed-loop replay (benchmark.replay expects live_* keys)
    fields = {f"live_{k}": c[k] for k in ("trial", "phase", "tx", "ty", "seg", "t")}
    fields.update(target_positions=c["target_positions"], hold_target_ms=c["hold_target_ms"], lags=np.array(lags))
    view = type("C", (), {"files": list(fields), "__getitem__": lambda self, k: fields[k]})()
    r = replay(view, P)
    s["sim_acquired"] = float(np.mean([x["acquired"] for x in r]))
    s["sim_end_err"] = float(np.median([x["end_error"] for x in r]))
    return s


def score_cl8(c, V):
    """Decoded direction vs cursor-to-goal direction, while the cursor is outside the goal (reach, move back)."""
    m = c["moving"]
    g, v = c["to_goal"][m], V[m]
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(v[:, 1], v[:, 0]) - np.arctan2(g[:, 1], g[:, 0]))))))
    reach = c["phase"][m] == 3
    tp = c["target_positions"]
    ok = []
    for tr in np.unique(c["trial"][c["trial"] > 0]):
        w = (c["trial"] == tr) & (c["phase"] == 3) & m
        if w.sum() < 3:
            continue
        ok.append(int(np.argmax(tp @ V[w].mean(0))) == int(c["target"][w][0]) - 1)
    return {"cl_in22": float(np.mean(ang < 22.5)), "cl_in45": float(np.mean(ang < 45)),
            "cl_reach_in45": float(np.mean(ang[reach] < 45)), "cl_back_in45": float(np.mean(ang[~reach] < 45)),
            "cl_trials_ok": float(np.mean(ok))}


def report(args) -> None:
    rep = Path(os.environ.get("EIGHT_TARGET_REPORT", OUT / "report"))
    rep.mkdir(parents=True, exist_ok=True)
    ol8, cl8 = _load("ol8"), _load("cl8")
    rows = {"logged decoder (ran live on cl8)": {"cl": score_cl8(cl8, cl8["vdec"])}}
    for cfg in CONFIGS:
        fs = sorted(glob.glob(str(PREDS / f"{cfg}__s*.npz")))
        if not fs:
            continue
        extra, kw, opt = CONFIGS[cfg]
        lags = [opt.get("lag", int(x)) for x in ol8["fold_lags"]]
        ps = [dict(np.load(f)) for f in fs]
        per = [score_ol8(ol8, p["pred"].astype(np.float64), p["y"].astype(np.float64), lags) for p in ps]
        ens = score_ol8(ol8, np.mean([p["pred"] for p in ps], 0).astype(np.float64), ps[0]["y"].astype(np.float64), lags)
        row = {"n": len(ps), "mean": {k: float(np.mean([q[k] for q in per])) for k in per[0]},
               "sd": {k: float(np.std([q[k] for q in per])) for k in per[0]}, "ensemble": ens}
        if "cl8_pred" in ps[0]:
            cl = [score_cl8(cl8, p["cl8_pred"].astype(np.float64)) for p in ps]
            row["cl"] = {k: float(np.mean([q[k] for q in cl])) for k in cl[0]}
            row["cl_ensemble"] = score_cl8(cl8, np.mean([p["cl8_pred"] for p in ps], 0).astype(np.float64))
        rows[cfg] = row
    (rep / "results.json").write_text(json.dumps(rows, indent=1))
    cols = [("vx", "R² vx", 3), ("vy", "R² vy", 3), ("in22", "±22.5°", 0), ("diag_in22", "diag ±22.5°", 0),
            ("in45", "±45°", 0), ("trials_ok", "trials ok", 0), ("sim_acquired", "sim acq", 0), ("sim_end_err", "sim err", 3)]
    clcols = [("cl_in22", "cl8 ±22.5°"), ("cl_in45", "cl8 ±45°"), ("cl_trials_ok", "cl8 trials ok")]

    def fmt(v, p):
        if v != v:
            return "—"
        return f"{100 * v:.0f}%" if p == 0 else f"{v:.{p}f}"

    md = [f"# {SUBJECT} decoder search", "", f"Held-out blocks of {OPEN['ol8']} (mean over 5 seeds; "
          "`ens` = the 5 seeds' predictions averaged). cl8 = held-out self-paced closed-loop session "
          f"{CLOSED['cl8']}, decoded by a model trained on all of the target session + extras.", "",
          "| config | " + " | ".join(h for _, h, _ in cols) + " | ens R² | ens ±22.5° | ens trials | " +
          " | ".join(h for _, h in clcols) + " |", "|---" * (len(cols) + 4 + len(clcols)) + "|"]
    for cfg, r in rows.items():
        if "mean" not in r:
            md.append(f"| {cfg} | " + " | " * (len(cols) + 3) + " | ".join(fmt(r["cl"][k], 0) for k, _ in clcols) + " |")
            continue
        m, e = r["mean"], r["ensemble"]
        cells = [fmt(m[k], p) for k, _, p in cols]
        cells += [f"{(e['vx'] + e['vy']) / 2:.3f}", fmt(e["in22"], 0), fmt(e["trials_ok"], 0)]
        cells += [fmt(r["cl"][k], 0) for k, _ in clcols] if "cl" in r else ["—"] * len(clcols)
        md.append(f"| {cfg} | " + " | ".join(cells) + " |")
    (rep / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ================================================================ CLI

# ================================================================ deployable checkpoint

def save_checkpoint(cfg: str, seed: int, out: str, device) -> None:
    """Train `cfg` on all of 16-07 + its extra sessions (the cl8 fit of run_job) and save a clench-CNN checkpoint
    that decoder.py loads. Click threshold: the best over the held-out 16-07 clench probabilities of run_job."""
    import subprocess as sp
    from types import SimpleNamespace

    import torch
    from analysis.clench_detect import REARM_WINDOWS, bestThreshold, clenchBursts

    extra, kw, opt = CONFIGS[cfg]
    assert "cl8" not in extra, "keep the 8-target closed-loop session out (it is the check)"
    feat = opt.get("feat", "base")
    spec = {**BASE_SPEC, **FEATS[feat]}
    ol8 = _load("ol8", feat)
    lag = opt.get("lag", int(ol8["lag"]))
    seqs = _openSeqs(ol8, lag)
    for k in extra:
        c = _load(k, feat)
        seqs += _closedSeqs(c) if bool(c["closed"]) else _openSeqs(c, opt.get("lag", int(c["lag"])))
    model, (mu, sd, ymu, ysd) = train(seqs, kw, seed, device, opt.get("aug", 0.0))

    held = np.load(PREDS / f"{cfg}__s{seed}.npz")
    env = SimpleNamespace(t_task=ol8["t"], kind=ol8["kind"], phase=ol8["phase"], target=ol8["target"])
    aligned = str(REPO / "Data" / "aligned" / f"{OPEN['ol8']}_aligned.npz")
    holdMs = 100
    holdN = int(round(holdMs / 1000 / spec["step_s"]))
    blocks = list(range(int(ol8["seg"].max()) + 1))
    thr = bestThreshold(env, ol8["seg"], blocks, held["clench"], clenchBursts(aligned, DROP), holdN)

    meta = json.loads(str(np.load(aligned)["meta"]))
    nCh = 16
    channels = [c for c in range(nCh) if c not in DROP]
    assert len(mu) == ol8["X"].shape[1]
    commit = sp.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cnn_config": model.config,
        "outputs": ["vx", "vy", "clench"],
        **{k: torch.tensor(np.ravel(v), dtype=torch.float32) for k, v in dict(mu=mu, sd=sd, ymu=ymu, ysd=ysd).items()},  # flat, as decoder.py expects
        "features": {"drop_channels": DROP, "channels": channels, "win_s": spec["win_s"], "step_s": spec["step_s"],
                     "causal": True, "running_level_tau_s": spec["level_tau_s"], "log": True,
                     "highpass_hz": spec["highpass_hz"], "lowpass_hz": spec["lowpass_hz"], "notch_hz": spec["notch_hz"],
                     "n_harmonics": spec["n_harmonics"], "ratios": spec["ratios"], "level_input": spec["level_input"],
                     "bands": spec["bands"], "td_features": spec["td_features"], "source": "live",
                     "shared_norm": False, "fs": float(meta["fs_estimated"])},
        "labels": {"kind": "planned cursor velocity (open loop) + ReFIT-style intended velocity (closed loop), clench",
                   "lag_ms": lag},
        "clench": {"threshold": float(thr), "hold_ms": holdMs, "rearm_windows": REARM_WINDOWS},
        "training": {"config": cfg, "session": OPEN["ol8"], "extra_sessions": [OPEN.get(k) or CLOSED[k] for k in extra],
                     "epochs": EPOCHS, "crop": CROP, "seed": seed, "git_commit": commit,
                     "script": "analysis/eight_target.py save"},
    }, out)
    print(f"saved {out}: {cfg} seed {seed}, {len(mu)} inputs, lag {lag} ms, click threshold {thr}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prep")
    pp.add_argument("--feats", nargs="*", default=[], help="featurizations to build besides the base caches")
    r = sub.add_parser("run")
    r.add_argument("--gpus", nargs="+", default=["0"])
    r.add_argument("--workers-per-gpu", type=int, default=6)
    r.add_argument("--configs", nargs="*", default=list(CONFIGS))
    r.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    w = sub.add_parser("worker")
    w.add_argument("--jobs", required=True)
    w.add_argument("--index", type=int, required=True)
    w.add_argument("--stride", type=int, required=True)
    sub.add_parser("report")
    sv = sub.add_parser("save", help="train one config on everything and save a deployable checkpoint")
    sv.add_argument("--config", required=True)
    sv.add_argument("--seed", type=int, default=0)
    sv.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.cmd == "prep":
        (OUT / "cache").mkdir(parents=True, exist_ok=True)
        from multiprocessing import get_context
        with get_context("spawn").Pool(12) as pool:
            res = [] if args.feats else ([pool.apply_async(prep_open, (k,)) for k in OPEN]
                                         + [pool.apply_async(prep_closed, (k,)) for k in CLOSED])
            res += [pool.apply_async(prep_feat, (k, f)) for f in args.feats for k in ["ol8", "cl8"] + FEAT_TSET]
            for x in res:
                print(x.get(), flush=True)
    elif args.cmd == "run":
        (PREDS).mkdir(parents=True, exist_ok=True)
        # slowest first (big training sets, long receptive fields)
        jobs = sorted([(c, s) for c in args.configs for s in args.seeds],
                      key=lambda j: -(len(CONFIGS[j[0]][0]) * 10 + len(CONFIGS[j[0]][1]["dilations"])))
        jf = OUT / "jobs.json"
        jf.write_text(json.dumps(jobs))
        n = len(args.gpus) * args.workers_per_gpu
        procs = []
        for i in range(n):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpus[i % len(args.gpus)], "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
            log = open(OUT / f"worker_{i}.log", "w")
            procs.append(subprocess.Popen([sys.executable, __file__, "worker", "--jobs", str(jf), "--index", str(i),
                                           "--stride", str(n)], env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"{len(jobs)} jobs on {n} workers (GPUs {args.gpus})", flush=True)
        print("worker exit codes", [p.wait() for p in procs])
    elif args.cmd == "worker":
        import torch
        torch.set_num_threads(2)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for cfg, s in json.loads(Path(args.jobs).read_text())[args.index :: args.stride]:
            print(run_job(cfg, s, device), flush=True)
    elif args.cmd == "save":
        import torch
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(args.config, args.seed, args.out, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        report(args)


if __name__ == "__main__":
    main()
