"""
Train the linear (ridge) and Kalman filter decoders on kept open-loop sessions, score them
with cross-validation, and write decoder files the closed loop loads like any other decoder.

    python tools/train_linear_decoders.py sessions/subject0/2026-11-08_16-16-10 sessions/subject0/2026-11-08_16-35-47 \
        sessions/subject0/2026-11-17_15-08-37 sessions/subject0/2026-11-17_16-07-15 \
        sessions/subject0/2026-11-18_18-22-47 sessions/subject0/2026-11-18_18-56-20 \
        --drop-channels 2 6 7 --name subject0

Writes decoders/linear_<name>.json ("kind": "linear") and decoders/kalman_<name>.json
("kind": "kalman"), and decoders/report_<name>.json with the cross-validated scores.
Point a closed-loop config's decoder.path at either file (e.g.
configs/center_out_8_closed_loop_linear_subject0.json). Sessions that are not aligned yet
are aligned first (tools/align_session.py). To recalibrate on a new day, run again with that
day's calibration session added (training takes about a minute).

Features (biogui/modules/center_out/live_features.py, fed the recorded packets as live, so
training sees exactly what the decoder gets live): every 50 ms, the RMS of the last 200 ms of
each kept channel after a causal 20 Hz high-pass and 60 Hz-harmonic notches, divided by one
global scale (median over channels, from the START screen) and by a 30 s running level.
  lin   those 13 linear envelopes (live: "log_inputs": false)
  log   the deployed CNN inputs: log channel ratios (each channel's log envelope minus their
        mean) plus that mean (14; live: log_inputs, ratios, level_input)
Labels: open-loop sessions: planned cursor velocity at window time - lag, trial windows (holds, cue,
clench and idle trials are 0), the lag chosen per session (analysis/protocol.choose_lag, 150-900 ms).
Closed-loop sessions (kept sessions run with a decoder) are relabelled ReFIT-style
(analysis/kalman.refit_session): the logged decoder speed pointed from the cursor to the goal while the
cursor is outside it, 0 elsewhere (holds, cue, clench, rest); their features are rebuilt by the live
code on the windows the decoder logged.
Models (current window only):
  ridge     velocity = coef @ x + intercept, ridge penalty chosen leave-one-block-out inside the
            training data (analysis/common.ridge); on lin and on log, the better one is written
  kalman    analysis/kalman.py: rectified velocity state, C, Q by least squares on lin, memory tau
            chosen from TAUS by the leave-one-session-out score
--no-cv skips the cross-validation and fits with --ridge-features and --tau (the daily recalibration in
tools/finetune_session.py uses it, with the choices of the decoder being recalibrated).
Cross-validation: (A) leave-one-block-out over all blocks of all sessions (a held-out block's own
session contributes its other blocks), (B) leave-one-session-out (a new day). Scores on held-out
trial windows: R^2 of vx and vy, decoded direction within 22.5 / 45 deg while the cursor moves
(planned speed > 20% of its maximum), and the decoded speed during holds, clench and idle trials
(true speed 0). The Kalman filter runs on through each held-out stretch, as it does live.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis.common import r2, ridge  # noqa: E402
from analysis.features import KIND_TRIAL  # noqa: E402
from analysis.kalman import fit_kalman, is_closed_loop, refit_session  # noqa: E402
from analysis.live_envelopes import live_envelopes  # noqa: E402
from analysis.protocol import DEFAULT_LAGS_MS, choose_lag, lag_labels  # noqa: E402
from analysis.velocity_models import HISTORY, stack_history  # noqa: E402
from biogui.modules.center_out.decoder import KalmanDecoder  # noqa: E402

TAUS = [0.1, 0.2, 0.4]
BASE_SPEC = {"win_s": 0.2, "step_s": 0.05, "highpass_hz": 20.0, "lowpass_hz": None, "notch_hz": 60.0,
             "n_harmonics": 8, "level_tau_s": 30.0, "history": 0}
FEATURE_SPEC = {"lin": {"log_inputs": False, "ratios": False, "level_input": False},
                "log": {"log_inputs": True, "ratios": True, "level_input": True}}


def load_closed(folder: Path) -> dict:
    """Live features and ReFIT labels of one kept closed-loop session."""
    import json
    c = refit_session(folder)
    session = json.load(open(next(folder.glob("*_cursor_session_*.json")), encoding="utf-8"))
    log = c["X"].astype(np.float64)
    use = c["mv"].astype(bool)
    hold = use & np.isin(c["phase"], [1, 4, 6, 7])
    return dict(name=f"{folder.parent.name}_{folder.name}", lin=np.exp(log[:, :-1] + log[:, -1:]), log=log,
                Y=c["Yrefit"].astype(np.float64), lag="ReFIT", use=use, block=c["seg"], trial=c["trial"], hold=hold,
                fs=session["decoder"]["features"]["fs"], channels=session["decoder"]["channels"])


def load_session(folder: Path, drop: list[int]) -> dict:
    """Live features, labels and bookkeeping of one kept session (closed-loop sessions: ReFIT labels)."""
    if is_closed_loop(folder):
        return load_closed(folder)
    subject, stamp = folder.parent.name, folder.name
    aligned = REPO / "Data" / "aligned" / f"{subject}_{stamp}_aligned.npz"
    if not aligned.exists():
        subprocess.run([sys.executable, str(REPO / "tools" / "align_session.py"), str(folder)], check=True)
    env = live_envelopes(str(aligned), drop, ratios=True, level_input=True)
    log = env.x.astype(np.float64)
    lin = np.exp(log[:, :-1] + log[:, -1:])  # = the live code's linear envelope / running level
    Ys = lag_labels(env, DEFAULT_LAGS_MS)
    use = (env.kind == KIND_TRIAL) & ~env.dropped
    # every window belongs to the block of the next trial window (rests go with the trial after them)
    tIdx = np.nonzero(env.trial > 0)[0]
    nxt = tIdx[np.minimum(np.searchsorted(tIdx, np.arange(len(env.trial))), len(tIdx) - 1)]
    block = np.minimum((env.trial[nxt] - 1) // 8, max(int(env.trial.max()) // 8, 1) - 1)
    groups = block[use] if block.max() >= 1 else (env.trial[use] - 1) // 4
    Xh = stack_history(log, HISTORY)[use]
    lag, _ = choose_lag(Xh, {k: v[use] for k, v in Ys.items()}, groups, np.ones(use.sum(), bool))
    hold = use & (np.isin(env.phase, [1, 4, 6, 7]) | (env.target == 9))
    return dict(name=f"{subject}_{stamp}", lin=lin, log=log, Y=Ys[lag], lag=lag, use=use, block=block,
                trial=env.trial, hold=hold, fs=env.fs, channels=env.channels)


def fit(model: str, feat: str, sessions: list[dict], rows: list[np.ndarray], tau: float | None = None):
    Z = np.vstack([s[feat][r] for s, r in zip(sessions, rows)])
    Y = np.vstack([s["Y"][r] for s, r in zip(sessions, rows)])
    if model == "ridge":
        groups = np.concatenate([i * 1000 + s["block"][r] for i, (s, r) in enumerate(zip(sessions, rows))])
        m = ridge(Z, Y, groups)
        return {"coef": m.coef_.tolist(), "intercept": m.intercept_.tolist(), "alpha": float(m.alpha_)}
    return fit_kalman(Z, Y, tau_s=tau, dt=BASE_SPEC["step_s"])


def decode(model: str, params: dict, Z: np.ndarray) -> np.ndarray:
    """Decoded velocity for consecutive windows Z, exactly as the live decoder computes it."""
    if model == "ridge":
        return Z @ np.asarray(params["coef"]).T + np.asarray(params["intercept"])
    kf = KalmanDecoder(params)
    return np.array([kf.predict(z) for z in Z])


def scores(Y, P, hold):
    s = r2(Y, P)
    sp, sph = np.hypot(*Y.T), np.hypot(*P.T)
    mv = sp > 0.2 * sp.max()
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[mv, 1], P[mv, 0]) - np.arctan2(Y[mv, 1], Y[mv, 0]))))))
    return {"vx": float(s[0]), "vy": float(s[1]), "in22": float(np.mean(ang < 22.5)), "in45": float(np.mean(ang < 45)),
            "hold_speed": float(np.median(sph[hold]))}


def cross_validate(sessions, models):
    """{scheme: {model label: scores}} for (A) leave-one-block-out and (B) leave-one-session-out."""
    out = {}
    for scheme in ("block", "session"):
        res = {}
        for label, (model, feat, tau) in models.items():
            Yall, Pall, Hall = [], [], []
            for i, s in enumerate(sessions):
                folds = np.unique(s["block"]) if scheme == "block" else [None]
                for b in folds:
                    held = s["block"] == b if b is not None else np.ones(len(s["block"]), bool)
                    rows = [x["use"] & ~(held if j == i else np.zeros(len(x["use"]), bool)) for j, x in
                            enumerate(sessions)]
                    if scheme == "session":
                        rows[i] = np.zeros(len(s["use"]), bool)
                    params = fit(model, feat, sessions, rows, tau)
                    P = decode(model, params, s[feat][held])  # runs on through the held-out stretch
                    m = s["use"][held]
                    Yall.append(s["Y"][held][m])
                    Pall.append(P[m])
                    Hall.append(s["hold"][held][m])
            res[label] = scores(np.vstack(Yall), np.vstack(Pall), np.concatenate(Hall))
            print(f"  {scheme:7s} {label:14s} vx {res[label]['vx']:6.3f} vy {res[label]['vy']:6.3f} "
                  f"±22.5° {res[label]['in22']:4.0%} ±45° {res[label]['in45']:4.0%} "
                  f"hold speed {res[label]['hold_speed']:.3f}", flush=True)
        out[scheme] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="kept open-loop session folders")
    ap.add_argument("--drop-channels", type=int, nargs="*", default=[2, 6, 7])
    ap.add_argument("--name", required=True, help="decoder name, e.g. subject0")
    ap.add_argument("--out-dir", default=str(REPO / "decoders"))
    ap.add_argument("--no-cv", action="store_true", help="skip cross-validation; use --ridge-features and --tau")
    ap.add_argument("--ridge-features", choices=["lin", "log"], default="lin")
    ap.add_argument("--tau", type=float, default=0.1, help="Kalman memory (s) with --no-cv")
    args = ap.parse_args()

    sessions = []
    for f in args.sessions:
        s = load_session(Path(f).resolve(), args.drop_channels)
        sessions.append(s)
        labels = "ReFIT intended velocity" if s["lag"] == "ReFIT" else f"lag {s['lag']} ms"
        print(f"{s['name']}: {s['use'].sum()} labelled windows, {labels}, blocks {s['block'].max() + 1}", flush=True)
    if len({tuple(s["channels"]) for s in sessions}) != 1:
        sys.exit("sessions have different channels")

    models = {"ridge lin": ("ridge", "lin", None), "ridge log": ("ridge", "log", None)}
    models.update({f"kalman {t:g}s": ("kalman", "lin", t) for t in sorted(set(TAUS) | {args.tau})})
    if args.no_cv:
        cv = {"session": {}, "block": {}}
        ridge_label, kalman_label = f"ridge {args.ridge_features}", f"kalman {args.tau:g}s"
    else:
        print("\ncross-validated, held-out trial windows:")
        cv = cross_validate(sessions, {k: v for k, v in models.items() if not k.startswith("kalman")
                                       or float(k.split()[1][:-1]) in TAUS})
        los = cv["session"]
        mean_r2 = lambda k: (los[k]["vx"] + los[k]["vy"]) / 2  # noqa: E731
        ridge_label = max(("ridge lin", "ridge log"), key=mean_r2)
        kalman_label = max((k for k in los if k.startswith("kalman")), key=mean_r2)
    fs = float(np.median([s["fs"] for s in sessions]))
    trained_on = {"sessions": [s["name"] for s in sessions], "lags_ms": [s["lag"] for s in sessions],
                  "drop_channels": args.drop_channels}
    os.makedirs(args.out_dir, exist_ok=True)
    written = {}
    for kind, label in (("linear", ridge_label), ("kalman", kalman_label)):
        model, feat, tau = models[label]
        params = fit(model, feat, sessions, [s["use"] for s in sessions], tau)
        bundle = {"kind": kind, "channels": sessions[0]["channels"],
                  "features": {"fs": fs, **BASE_SPEC, **FEATURE_SPEC[feat]}, **params,
                  "trained_on": {**trained_on, "model": label,
                                 "cv_leave_one_session_out": cv["session"].get(label),
                                 "cv_leave_one_block_out": cv["block"].get(label)}}
        path = Path(args.out_dir) / f"{kind}_{args.name}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(bundle, fh, indent=1)
        written[kind] = str(path)
        print(f"wrote {path} ({label}, {feat} features)")
    with open(Path(args.out_dir) / f"report_{args.name}.json", "w", encoding="utf-8") as fh:
        json.dump({"trained_on": trained_on, "cv": cv, "written": written}, fh, indent=1)


if __name__ == "__main__":
    main()
