"""
Latency search: shorter RMS windows and faster steps, CNN memory, and a Kalman filter for smoothing (subject0).

    python analysis/latency_search.py prep
    python analysis/latency_search.py run [--settings w200s50 w100s25 w50s10] [--mems full short none] [--seeds 0 1 2]
    python analysis/latency_search.py report

Question: can we decode with less delay by feeding the decoder fast, noisy inputs (short windows, fast steps)
and letting a Kalman filter do the smoothing, instead of the 200 ms RMS window, 50 ms step and the CNN's 1.5 s
memory? Inputs everywhere: the live features with line length (log channel ratios of RMS and of line length,
plus the overall level; 27 inputs), running level 30 s, as deployed for clench_subject0_..._level_ratios_ll.pt.

Grid:
  settings  RMS window / step: w200s50 (now), w100s25, w50s10
  memory    the CNN's receptive field, kept in seconds across steps:
              full   about 1.5 s (the deployed d8 CNN at 50 ms: 31 windows)
              short  about 150 ms
              none   the current window only: kernel-1 layers, so still nonlinear, but no history
  decoder   each trained CNN decodes directly ("cnn") and through a Kalman filter on its last hidden layer
            (32 values; "kf0.1", "kf0.2": memory tau 0.1 / 0.2 s, analysis/kalman.fit_kalman, as
            tools/train_latent_kalman.py), so with and without the filter share the CNN.

Data and protocol as analysis/latent_kalman.py (I-Ting's), leave-one-day-out over two test days:
  train  every open-loop session (same mapping since 11-08) not recorded on the test day: 2026-11-08 x2,
         2026-11-17 15:08 and 16:07, 2026-11-18 18:22 and 18:56, 2026-11-19 15:45 (planned velocity at each
         session's lag, chosen at 200/50 by eight_target.prep_open; clench labels as in clench_detect); no
         closed-loop data
  test   recalibrated on each test day's calibration (2026-11-18 18:22, 18:56; 2026-11-19 15:45): the CNN's linear
         readout or the filter's C, d, Q refitted on the calibration (leave-one-block-out for its own scores), then
         the closed-loop runs after it decoded offline from their recorded EMG (2026-11-18 18:27, 19:03, 19:16;
         2026-11-19 16:30, 17:10, 17:22, the old model's runs).
Scores, open loop (calibration, held-out blocks): R^2 vx / vy, direction within 22.5 / 45 deg while moving, speed
while the label is still, roughness (median |change of the decoded velocity| per second while moving), and the
delay of the decoded speed behind the label (cross-correlation peak, refined between steps by a parabola).
Closed loop (offline): direction vs cursor-to-goal (eight_target.score_cl8), median speed toward the goal.
Writes Data/latency_search/{cache,preds} and analysis/LATENCY_RESULTS.md.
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
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import analysis.eight_target as et  # noqa: E402
from analysis.decoder_quickstart import CausalConv1d, cutCrops  # noqa: E402
from analysis.kalman import fit_kalman  # noqa: E402

OUT = REPO / "Data" / "latency_search"
DROP = [2, 6, 7]
OPEN = {"ol4a": "subject0_2026-11-08_16-16-10", "ol4b": "subject0_2026-11-08_16-35-47",
        "cal4": "subject0_2026-11-17_15-08-37", "ol8": "subject0_2026-11-17_16-07-15",
        "cal18a": "subject0_2026-11-18_18-22-47", "cal18b": "subject0_2026-11-18_18-56-20",
        "cal19": "subject0_2026-11-19_15-45-33"}
CLOSED = {"cl1827": "sessions/subject0_closed_loop/2026-11-18_18-27-33",
          "cl1903": "sessions/subject0_closed_loop/2026-11-18_19-03-36",
          "cl1916": "sessions/subject0_closed_loop/2026-11-18_19-16-11",
          "cl1630": "sessions/subject0_closed_loop/2026-11-19_16-30-25",
          "cl1710": "sessions/subject0_closed_loop/2026-11-19_17-10-41",
          "cl1722": "sessions/subject0_closed_loop/2026-11-19_17-22-25"}
DAY = {"ol4a": "11-08", "ol4b": "11-08", "cal4": "11-17", "ol8": "11-17", "cal18a": "11-18", "cal18b": "11-18",
       "cal19": "11-19"}
CAL_FOR = {"cal18a": ["cl1827"], "cal18b": ["cl1903", "cl1916"], "cal19": ["cl1630", "cl1710", "cl1722"]}
TEST_DAYS = ["11-18", "11-19"]  # leave-one-day-out: each is tested by models trained on all other days' open loop
SETTINGS = {"w200s50": (0.2, 0.05), "w100s25": (0.1, 0.025), "w50s10": (0.05, 0.01)}
# memory -> (kernel, dilations) per step; receptive field 1 + (kernel - 1) * sum(dilations) windows
MEMS = {
    "full": {0.05: (3, (1, 2, 4, 8)), 0.025: (3, (1, 2, 4, 8, 16)), 0.01: (3, (1, 2, 4, 8, 16, 32, 12))},
    "short": {0.05: (3, (1,)), 0.025: (3, (1, 2)), 0.01: (3, (1, 2, 4))},
    "none": {0.05: (1, (1, 1, 1, 1)), 0.025: (1, (1, 1, 1, 1)), 0.01: (1, (1, 1, 1, 1))},
}
TAUS = (0.1, 0.2)
CROP_S, BATCH, EPOCHS = 6.4, 16, 150
TD = ["ll"]


# ================================================================ data

def _lags() -> dict:
    """Each open-loop session's label lag (ms), chosen at 200/50 as eight_target.prep_open does (cached)."""
    path = OUT / "cache" / "lags.json"
    if path.exists():
        return json.loads(path.read_text())
    et.OUT, et.OPEN = OUT / "base", OPEN
    (OUT / "base" / "cache").mkdir(parents=True, exist_ok=True)
    lags = {}
    for k in OPEN:
        if not (OUT / "base" / "cache" / f"{k}.npz").exists():
            print(et.prep_open(k), flush=True)
        lags[k] = int(np.load(OUT / "base" / "cache" / f"{k}.npz")["lag"])
    path.write_text(json.dumps(lags))
    return lags


def _spec(win, step):
    return dict(win_s=win, step_s=step, ratios=True, level_input=True, td_features=TD)


def prep_open(key: str, setting: str, lag: int) -> str:
    from analysis.causal_check import velocity
    from analysis.clench_detect import IGNORE, clenchBursts, clenchLabels
    from analysis.features import KIND_TRIAL
    from analysis.live_envelopes import live_envelopes

    out = OUT / "cache" / f"{key}__{setting}.npz"
    if out.exists():
        return f"{out.name}: exists"
    win, step = SETTINGS[setting]
    aligned = str(REPO / "Data" / "aligned" / f"{OPEN[key]}_aligned.npz")
    env = live_envelopes(aligned, DROP, **_spec(win, step))
    mv = (env.kind == KIND_TRIAL) & ~env.dropped
    yc = clenchLabels(env, clenchBursts(aligned, DROP))
    yc[env.dropped] = IGNORE
    np.savez_compressed(out, X=env.x.astype(np.float32), V=velocity(env, lag / 1000)[:, :2].astype(np.float32),
                        mv=mv, yc=yc, seg=et._segments(env.trial), t=env.t_task, trial=env.trial, phase=env.phase,
                        target=env.target, lag=lag)
    return f"{out.name}: {env.x.shape}, lag {lag} ms"


def prep_closed(key: str, setting: str) -> str:
    """The recorded EMG through the live features at this setting; the cursor state at each window from the logs."""
    from align_session import findSessionFiles
    from check_trigger_alignment import readBio
    from train_placeholder_decoder import packets
    from biogui.modules.center_out.live_features import LiveFeatures

    out = OUT / "cache" / f"{key}__{setting}.npz"
    if out.exists():
        return f"{out.name}: exists"
    win, step = SETTINGS[setting]
    folder = REPO / CLOSED[key]
    session = json.load(open(glob.glob(str(folder / "*_cursor_session_*.json"))[0]))
    dec = et._readCsv(glob.glob(str(folder / "*_cursor_decoder_*.csv"))[0])
    log = et._readCsv(glob.glob(str(folder / "*_cursor_log_*.csv"))[0])
    decTs = np.array(dec["device_ts_us"], float)
    decWall = np.array(dec["t_wall"], float)
    keep = session["decoder"]["channels"]
    assert keep == [c for c in range(16) if c not in DROP], keep
    fs = session["decoder"]["features"]["fs"]
    live = LiveFeatures(keep, {"fs": fs, "log_inputs": True, "level_tau_s": 30.0, **_spec(win, step)})
    X, T = [], []
    for emg, ts, _ in packets(readBio(findSessionFiles(str(folder))[2])):
        if float(ts[-1, 0]) + 2507 >= decTs[0]:  # calibrate just before the first logged output, as live
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                X.append(w.x)
                T.append(w.device_ts_us)
    X, T = np.array(X), np.array(T)
    # headset time -> host wall time, from the decoder log (a straight line fits it to well under a step)
    a, b = np.polyfit(decTs, decWall, 1)
    wall = a * T + b
    ok = (wall >= decWall[0] - step) & (wall <= decWall[-1] + step)
    X, wall = X[ok], wall[ok]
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
    moving = np.isin(phase, (3, 5)) & (np.hypot(toGoal[:, 0], toGoal[:, 1]) > et.TOL)
    np.savez_compressed(out, X=X.astype(np.float32), trial=trial, phase=phase, target=target, to_goal=toGoal,
                        moving=moving, target_positions=np.array(list(session["targetPositions"].values()), float))
    return f"{out.name}: {X.shape}, {moving.sum()} windows moving toward a goal, {trial.max()} trials"


def prep(args):
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    lags = _lags()
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(os.environ.get("LATENCY_PREP_WORKERS", 8))) as pool:
        res = [pool.apply_async(prep_open, (k, s, lags[k])) for s in args.settings for k in OPEN]
        res += [pool.apply_async(prep_closed, (k, s)) for s in args.settings for k in CLOSED]
        for r in res:
            print(r.get(), flush=True)


def load(key, setting):
    return dict(np.load(OUT / "cache" / f"{key}__{setting}.npz"))


# ================================================================ model

class Net(nn.Module):
    """The deployed clench CNN's layout (clench_detect.ClenchCNN): 1x1 input layer, residual causal conv blocks,
    1x1 heads (vx, vy, clench); returns the last hidden layer too, for the Kalman filter."""

    def __init__(self, nIn, kernel, dilations, nHidden=32, dropout=0.4):
        super().__init__()
        self.inp = nn.Conv1d(nIn, nHidden, 1)
        self.blocks = nn.ModuleList(nn.Sequential(CausalConv1d(nHidden, nHidden, kernel, d), nn.GELU(),
                                                  nn.Dropout(dropout)) for d in dilations)
        self.out = nn.Conv1d(nHidden, 3, 1)

    def forward(self, x):
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return h, self.out(h)


def train(setting, mem, seed, device, keys):
    win, step = SETTINGS[setting]
    kernel, dil = MEMS[mem][step]
    seqs = []
    for k in keys:
        c = load(k, setting)
        for b in range(int(c["seg"].max()) + 1):
            s = c["seg"] == b
            seqs.append((c["X"][s].T.astype(np.float64), c["V"][s].T.astype(np.float64), c["mv"][s], c["yc"][s]))
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xall = np.hstack([X for X, *_ in seqs])
    mu, sd = Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8
    ysd = np.hstack([Y[:, M] for _, Y, M, _ in seqs]).std(1, keepdims=True) + 1e-8
    yc = np.hstack([c for *_, c in seqs])
    posWeight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    T = lambda A: torch.tensor(A, dtype=torch.float32, device=device)  # noqa: E731
    data = [(T((X - mu) / sd), T(np.vstack([Y / ysd, np.maximum(c, 0)[None]])), T(np.vstack([M, c >= 0])))
            for X, Y, M, c in seqs]
    net = Net(len(mu), kernel, dil).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posWeight, device=device), reduction="none")
    crop = int(round(CROP_S / step))
    for _ in range(EPOCHS):
        net.train()
        crops = cutCrops(data, crop, g)
        for idx in torch.randperm(len(crops), generator=g).split(BATCH):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))
            _, out = net(X)
            mv, mc = M[:, 0] > 0, M[:, 1] > 0
            loss = ((out[:, :2] - Y[:, :2]) ** 2).mean(1)[mv].mean()
            if mc.any():
                loss = loss + bce(out[:, 2], Y[:, 2])[mc].mean() / posWeight
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return {"net": net, "mu": mu, "sd": sd, "ysd": ysd, "device": device, "step": step}


def hidden(model, X):
    """Last hidden layer (T, 32) and the clench probability (T,) over a whole recording, causally."""
    x = torch.tensor(((X.T - model["mu"]) / model["sd"])[None], dtype=torch.float32, device=model["device"])
    with torch.no_grad():
        h, out = model["net"](x)
    return h[0].cpu().numpy().T.astype(np.float64), torch.sigmoid(out[0, 2]).cpu().numpy().astype(np.float64)


HOLD_S, REARM_S = 0.1, 0.15  # live click rule: above threshold for 100 ms; re-arm after 3 windows of 50 ms below


def _clickRule(step):
    import analysis.clench_detect as cd
    cd.REARM_WINDOWS = max(1, int(round(REARM_S / step)))  # clench_detect.clicks reads it at call time
    return cd, int(round(HOLD_S / step))


def click_scores_open(cal, c, pc, step):
    """Clicks on the calibration (CNN clench output, not recalibrated), threshold chosen on the other blocks."""
    from types import SimpleNamespace
    cd, holdN = _clickRule(step)
    env = SimpleNamespace(t_task=c["t"], kind=np.where(c["trial"] > 0, 2, 0), phase=c["phase"], target=c["target"])
    bursts = cd.clenchBursts(str(REPO / "Data" / "aligned" / f"{OPEN[cal]}_aligned.npz"), DROP)
    blocks = list(np.unique(c["seg"]))
    r = cd.nestedThresholdScores(env, c["seg"], blocks, pc, bursts, holdN)
    thr = cd.bestThreshold(env, c["seg"], blocks, pc, bursts, holdN)
    return {"hits": r["hits"], "bursts": r["bursts"], "false_per_min": r["false_per_min"],
            "latency_ms": r["latency_ms_median"]}, thr


def click_scores_closed(c, pc, thr, step):
    """Clicks on a recorded closed loop at the calibration's threshold: CLENCH phases clicked, clicks outside them."""
    cd, holdN = _clickRule(step)
    k = cd.clicks(pc, thr, holdN)
    inClench = c["phase"][k] == cd.CLENCH_PHASE
    phases = {(int(t)) for t in c["trial"][c["phase"] == cd.CLENCH_PHASE]}
    hit = {int(t) for t in c["trial"][k[inClench]]}
    minutes = len(pc) * step / 60
    return {"clench_hit": len(hit & phases) / max(len(phases), 1), "false_per_min": float((~inClench).sum() / minutes)}


def fit_readout(kind, F, V, step):
    if kind == "cnn":
        from sklearn.linear_model import RidgeCV
        from analysis.common import ALPHAS
        return RidgeCV(alphas=ALPHAS).fit(F, V)
    return fit_kalman(F, V, tau_s=float(kind[2:]), dt=step)


def decode(kind, p, F):
    if kind == "cnn":
        return p.predict(F)
    from biogui.modules.center_out.decoder import _KalmanFilter
    kf = _KalmanFilter(p)
    return np.array([kf.step(z) for z in F])


# ================================================================ scores

def delay_ms(y, p, step):
    """How far p trails y (ms): the cross-correlation peak over shifts of -10..+40 steps' worth, refined by a parabola."""
    n = int(round(0.6 / step))
    shifts = list(range(-n // 4, n + 1))
    cc = []
    for k in shifts:
        a, b = (y[: len(y) - k], p[k:]) if k >= 0 else (y[-k:], p[: len(p) + k])
        cc.append(np.corrcoef(a, b)[0, 1])
    i = int(np.argmax(cc))
    frac = 0.0
    if 0 < i < len(cc) - 1:
        den = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        frac = 0.5 * (cc[i - 1] - cc[i + 1]) / den if den else 0.0
    return 1000 * step * (shifts[i] + frac)


def open_scores(c, P, step):
    from analysis.common import r2
    m = c["mv"].astype(bool)
    Y = c["V"].astype(np.float64)
    s = r2(Y[m], P[m])
    sp, sph = np.hypot(*Y.T), np.hypot(*P.T)
    moving = m & (sp > 0.2 * sp[m].max())
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[:, 1], P[:, 0]) - np.arctan2(Y[:, 1], Y[:, 0]))))))
    dv = np.hypot(*np.diff(P, axis=0).T) / step
    same = (c["trial"][1:] == c["trial"][:-1]) & moving[1:]
    return {"vx": float(s[0]), "vy": float(s[1]), "in22": float(np.mean(ang[moving] < 22.5)),
            "in45": float(np.mean(ang[moving] < 45)), "still": float(np.median(sph[m & (sp < 0.01)])),
            "rough": float(np.median(dv[same])), "delay_ms": float(delay_ms(sp, sph, step))}


def closed_scores(c, V):
    s = et.score_cl8(c, V)
    m = c["moving"] & (c["phase"] == 3)
    u = c["to_goal"][m] / np.hypot(*c["to_goal"][m].T)[:, None]
    s["toward"] = float(np.median(np.sum(V[m] * u, 1)))
    return s


def evaluate(model, setting, day):
    step = SETTINGS[setting][1]
    res = {}
    for cal, closed in CAL_FOR.items():
        if DAY[cal] != day:
            continue
        c = load(cal, setting)
        F, pc = hidden(model, c["X"].astype(np.float64))
        m, seg = c["mv"].astype(bool), c["seg"]
        V = c["V"].astype(np.float64)
        res[f"click|{cal}"], thr = click_scores_open(cal, c, pc, step)
        Fc = {}
        for k in closed:
            ck = load(k, setting)
            Fc[k], pk = hidden(model, ck["X"].astype(np.float64))
            res[f"click|{k}"] = click_scores_closed(ck, pk, thr, step)
        for kind in ["cnn"] + [f"kf{t}" for t in TAUS]:
            P = np.zeros((len(F), 2))
            for b in np.unique(seg):  # leave-one-block-out within the calibration
                tr, te = m & (seg != b), seg == b
                P[te] = decode(kind, fit_readout(kind, F[tr], V[tr], step), F[te])
            res[f"{kind}|{cal}"] = open_scores(c, P, step)
            p = fit_readout(kind, F[m], V[m], step)
            for k in closed:
                res[f"{kind}|{k}"] = closed_scores(load(k, setting), decode(kind, p, Fc[k]))
    return res


def run(args):
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("LATENCY_THREADS", 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for setting in args.settings:
        for mem in args.mems:
            for seed in args.seeds:
                path = OUT / "preds" / f"{setting}__{mem}__s{seed}.json"
                if path.exists() and not args.force:
                    continue
                t0 = time.time()
                res = {"setting": setting, "mem": mem, "seed": seed, "train_on": {}}
                for day in TEST_DAYS:
                    keys = [k for k in OPEN if DAY[k] != day]
                    res["train_on"][day] = keys
                    model = train(setting, mem, seed, device, keys)
                    res.update(evaluate(model, setting, day))
                res["run_s"] = time.time() - t0
                path.write_text(json.dumps(res, indent=1))
                show = [f"{kd} {res[f'{kd}|cal19']['in22']:.0%} delay {res[f'{kd}|cal19']['delay_ms']:.0f} ms "
                        f"cl {np.mean([res[f'{kd}|{k}']['cl_in22'] for k in CLOSED]):.0%}"
                        for kd in ["cnn"] + [f"kf{t}" for t in TAUS]]
                print(f"{setting} {mem} s{seed}: {res['run_s']:.0f} s; " + "; ".join(show),
                      flush=True)


# ================================================================ deployable checkpoint

def save(args):
    """Train one setting / memory on every open-loop day and save a clench-CNN checkpoint decoder.py loads.
    Click threshold: the best on 2026-11-19's calibration for the same model trained without 11-19."""
    import subprocess as sp
    from analysis.clench_detect import ClenchCNN
    setting, mem = args.settings[0], args.mems[0]
    win, step = SETTINGS[setting]
    kernel, dil = MEMS[mem][step]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = args.seeds[0]
    held = train(setting, mem, seed, device, [k for k in OPEN if DAY[k] != "11-19"])
    c = load("cal19", setting)
    _, thr = click_scores_open("cal19", c, hidden(held, c["X"].astype(np.float64))[1], step)
    keys = list(OPEN)
    model = train(setting, mem, seed, device, keys)
    net = ClenchCNN(len(model["mu"]), kernel=kernel, dilations=dil)
    net.load_state_dict({k: v.cpu() for k, v in model["net"].state_dict().items()})
    meta = json.loads(str(np.load(REPO / "Data" / "aligned" / f"{OPEN['ol8']}_aligned.npz")["meta"]))
    commit = sp.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    flat = lambda a: torch.tensor(np.ravel(a), dtype=torch.float32)  # noqa: E731
    torch.save({
        "state_dict": net.state_dict(), "cnn_config": net.config, "outputs": ["vx", "vy", "clench"],
        "mu": flat(model["mu"]), "sd": flat(model["sd"]), "ymu": flat(np.zeros(2)), "ysd": flat(model["ysd"]),
        "features": {"drop_channels": DROP, "channels": [c for c in range(16) if c not in DROP], "win_s": win,
                     "step_s": step, "causal": True, "running_level_tau_s": 30.0, "log": True, "highpass_hz": 20.0,
                     "lowpass_hz": None, "notch_hz": 60.0, "n_harmonics": 8, "ratios": True, "level_input": True,
                     "bands": [], "td_features": TD, "source": "live", "shared_norm": False,
                     "fs": float(meta["fs_estimated"])},
        "labels": {"kind": "planned cursor velocity (open loop; each session at its own lag), clench", "lag_ms": 300},
        "clench": {"threshold": float(thr), "hold_ms": int(HOLD_S * 1000), "rearm_windows": int(round(REARM_S / step))},
        "training": {"config": f"{setting} {mem}", "sessions": [OPEN[k] for k in keys], "epochs": EPOCHS,
                     "crop_s": CROP_S, "seed": seed, "git_commit": commit, "script": "analysis/latency_search.py save"},
    }, args.out)
    print(f"saved {args.out}: {setting} {mem}, {len(model['mu'])} inputs, receptive field "
          f"{1 + (kernel - 1) * sum(dil)} window(s), click threshold {thr}", flush=True)


# ================================================================ report

def report(args):
    rows = {}
    for p in sorted((OUT / "preds").glob("*.json")):
        r = json.loads(p.read_text())
        rows.setdefault((r["setting"], r["mem"]), []).append(r)
    kinds = ["cnn"] + [f"kf{t}" for t in TAUS]
    cals, closed = list(CAL_FOR), list(CLOSED)

    def mean(rs, kind, keys, f):
        return float(np.mean([r[f"{kind}|{k}"][f] for r in rs for k in keys]))

    memLabel = {"full": "1.5 s", "short": "150 ms", "none": "current window"}
    lines = ["# Latency search: window / step, CNN memory, Kalman smoothing", "",
             "_Generated by `python analysis/latency_search.py report`; protocol in the module docstring. Inputs: "
             "RMS + line length ratios + level (27). Every row is recalibrated on the test day's calibration "
             "(readout or Kalman C, d, Q refitted). Open loop: the three test calibrations (2026-11-18 18:22, 18:56; "
             "2026-11-19 15:45), held-out blocks, averaged. Closed loop: offline decodes of the six recorded runs "
             "(2026-11-18 x3, 2026-11-19 old model x3), averaged. Means over seeds._", "",
             "| window / step | CNN memory | decoder | seeds | R² vx | R² vy | ±22.5° | ±45° | delay ms | still speed "
             "| roughness /s | closed ±22.5° | closed ±45° | closed trials ok | toward goal |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (setting, mem), rs in sorted(rows.items(), key=lambda kv: (list(SETTINGS).index(kv[0][0]),
                                                                   list(MEMS).index(kv[0][1]))):
        w, s = SETTINGS[setting]
        for kind in kinds:
            cells = [f"{mean(rs, kind, cals, f):.2f}" for f in ("vx", "vy")]
            cells += [f"{mean(rs, kind, cals, f):.0%}" for f in ("in22", "in45")]
            cells += [f"{mean(rs, kind, cals, 'delay_ms'):.0f}", f"{mean(rs, kind, cals, 'still'):.3f}",
                      f"{mean(rs, kind, cals, 'rough'):.2f}"]
            cells += [f"{mean(rs, kind, closed, f):.0%}" for f in ("cl_in22", "cl_in45", "cl_trials_ok")]
            cells += [f"{mean(rs, kind, closed, 'toward'):.3f}"]
            dec = "CNN" if kind == "cnn" else f"+ Kalman τ {kind[2:]} s"
            lines.append(f"| {int(w * 1000)} / {int(s * 1000)} ms | {memLabel[mem]} | {dec} | {len(rs)} | "
                         + " | ".join(cells) + " |")
    lines += ["", "## Clicks (the CNN's clench output; the Kalman filter does not change them)", "",
              "Live click rule: above threshold for 100 ms, re-arm after 150 ms below half of it. Calibrations: "
              "threshold chosen on the other blocks, the clench output not recalibrated. Closed loop: the "
              "calibration's threshold; a false click is one outside a CLENCH phase.", "",
              "| window / step | CNN memory | seeds | calibration hits | calibration false /min | click latency ms "
              "| closed CLENCH phases clicked | closed false /min |", "|---|---|---|---|---|---|---|---|"]
    for (setting, mem), rs in sorted(rows.items(), key=lambda kv: (list(SETTINGS).index(kv[0][0]),
                                                                   list(MEMS).index(kv[0][1]))):
        if not all(f"click|{cals[0]}" in r for r in rs):
            continue
        w, s = SETTINGS[setting]
        hits = np.mean([sum(r[f"click|{k}"]["hits"] for k in cals) for r in rs])
        bursts = rs[0] and sum(rs[0][f"click|{k}"]["bursts"] for k in cals)
        fpm = np.mean([r[f"click|{k}"]["false_per_min"] for r in rs for k in cals])
        lat = np.mean([r[f"click|{k}"]["latency_ms"] for r in rs for k in cals if r[f"click|{k}"]["latency_ms"] is not None])
        chit = np.mean([r[f"click|{k}"]["clench_hit"] for r in rs for k in closed])
        cfpm = np.mean([r[f"click|{k}"]["false_per_min"] for r in rs for k in closed])
        lines.append(f"| {int(w * 1000)} / {int(s * 1000)} ms | {memLabel[mem]} | {len(rs)} | {hits:.1f} of {bursts} | "
                     f"{fpm:.2f} | {lat:.0f} | {chit:.0%} | {cfpm:.2f} |")
    out = REPO / "analysis" / "LATENCY_RESULTS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "run", "report", "save"])
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--mems", nargs="*", default=list(MEMS))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", help="save: checkpoint path")
    args = ap.parse_args()
    {"prep": prep, "run": run, "report": report, "save": save}[args.cmd](args)


if __name__ == "__main__":
    main()
