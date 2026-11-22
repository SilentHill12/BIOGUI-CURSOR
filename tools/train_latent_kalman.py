"""
Add a Kalman filter on a CNN's last hidden layer to a CNN (or clench CNN) checkpoint: the
"latent Kalman" decoder (LatentKalmanDecoder in biogui/modules/center_out/decoder.py).

    python tools/train_latent_kalman.py models/<cnn>.pt sessions/subject0/<calibration stamp> [more sessions] \
        [--out models/<cnn>_lkf.pt]

The CNN is kept as it is. On the given kept open-loop sessions (best: ones the CNN was not trained
on, e.g. the day's calibration after the usual fine-tune, so the fit is not in-sample for the CNN)
the script
- builds the checkpoint's own live features (analysis/live_envelopes.checkpoint_envelopes) and
  runs the CNN over each session in one causal pass, keeping its last hidden layer h (32 values
  per 50 ms window) and its velocity output;
- labels: open-loop sessions: planned cursor velocity at window time - lag, the lag chosen per
  session (analysis/protocol.choose_lag), trial windows only; closed-loop sessions: ReFIT-style
  intended velocity (analysis/kalman.refit_session: the logged decoder speed pointed from the cursor
  to the goal while outside it, 0 elsewhere), features rebuilt by the live code with the checkpoint's
  settings on the windows the decoder logged;
- fits the Kalman filter of analysis/kalman.py on h: rectified velocity state, C, d, Q by least
  squares, memory tau chosen from TAUS by leave-one-block-out over the given sessions;
- prints the held-out scores of the Kalman filter next to the CNN's own output on the same windows;
- with --fixed-level, builds the features with the level held at that value (decoder.fixedLevel live);
- writes the checkpoint with a "kalman" entry. Load it like any CNN checkpoint (decoder.path in the
  config); clicks still come from the CNN's clench output.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis.common import r2  # noqa: E402
from analysis.features import KIND_TRIAL  # noqa: E402
from analysis.kalman import fit_kalman, is_closed_loop, latent_states, refit_session  # noqa: E402
from analysis.live_envelopes import checkpoint_envelopes  # noqa: E402
from analysis.protocol import DEFAULT_LAGS_MS, choose_lag, lag_labels  # noqa: E402
from analysis.velocity_models import HISTORY, stack_history  # noqa: E402
from biogui.modules.center_out.decoder import CnnDecoder, RnnDecoder, _KalmanFilter  # noqa: E402

TAUS = [0.1, 0.2, 0.4]


def load_closed(folder: Path, model, ckpt: dict, checkpoint: str, fixed_level: float | None = None,
                drop_slow_s: float | None = None) -> dict:
    """The checkpoint's live inputs on a closed-loop session's logged windows, its hidden layer, and ReFIT labels."""
    import csv
    from biogui.modules.center_out.decoder import loadDecoder
    from check_trigger_alignment import readBio
    from train_placeholder_decoder import packets

    c = refit_session(folder)
    rows = list(csv.DictReader(open(next(folder.glob("*_cursor_decoder_*.csv")), newline="")))
    wall2ts = {float(r["t_wall"]): round(float(r["device_ts_us"])) for r in rows}
    _, live, _ = loadDecoder(checkpoint)
    if fixed_level is not None:  # as a closed loop with decoder.fixedLevel
        live.setFixedLevel(fixed_level)
    first, got = float(rows[0]["device_ts_us"]), {}
    for emg, ts, _ in packets(readBio(str(next(folder.glob("*.bio"))))):
        if float(ts[-1, 0]) + 2507 >= first:  # calibrated just before the first logged output, as live
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                got[round(w.device_ts_us)] = w.x
    X = np.array([got[wall2ts[w]] for w in c["wall"]], dtype=np.float64)
    h, v = latent_states(model, ckpt, X)
    use = c["mv"].astype(bool)
    dropped = []
    if drop_slow_s is not None:  # ReFIT assumes the subject aimed at the goal; slow segments often did not
        session = json.loads(next(folder.glob("*_cursor_session_*.json")).read_text(encoding="utf-8"))
        for i, t in enumerate(session["trials"], start=1):
            for phase, key in ((3, "reach_ms"), (5, "return_ms")):
                ms = t.get(key)
                if ms is None or ms > drop_slow_s * 1000:  # None: timed out
                    use &= ~((c["trial"] == i) & (c["phase"] == phase))
                    dropped.append(f"{i}{'out' if phase == 3 else 'back'}")
        print(f"  {folder.name}: left out slow (> {drop_slow_s:g} s) segments: {', '.join(dropped) or 'none'}", flush=True)
    return dict(name=f"{folder.parent.name}_{folder.name}", h=h, cnn=v, Y=c["Yrefit"].astype(np.float64), lag="ReFIT",
                use=use, block=c["seg"], dropped=dropped)


def load_session(folder: Path, model, ckpt: dict, checkpoint: str, fixed_level: float | None = None,
                 drop_slow_s: float | None = None) -> dict:
    if is_closed_loop(folder):
        return load_closed(folder, model, ckpt, checkpoint, fixed_level, drop_slow_s)
    subject, stamp = folder.parent.name, folder.name
    aligned = REPO / "Data" / "aligned" / f"{subject}_{stamp}_aligned.npz"
    if not aligned.exists():
        subprocess.run([sys.executable, str(REPO / "tools" / "align_session.py"), str(folder)], check=True)
    env = checkpoint_envelopes(str(aligned), {**ckpt["features"], "fixed_level": fixed_level})
    h, v = latent_states(model, ckpt, env.x.astype(np.float64))
    use = (env.kind == KIND_TRIAL) & ~env.dropped
    tIdx = np.nonzero(env.trial > 0)[0]
    nxt = tIdx[np.minimum(np.searchsorted(tIdx, np.arange(len(env.trial))), len(tIdx) - 1)]
    nBlocks = max(int(env.trial.max()) // 8, 1)
    block = np.minimum((env.trial[nxt] - 1) // 8, nBlocks - 1)
    if nBlocks < 2:  # short calibrations: blocks of 4 trials
        block = np.minimum((env.trial[nxt] - 1) // 4, max(int(env.trial.max()) // 4, 1) - 1)
    Ys = lag_labels(env, DEFAULT_LAGS_MS)
    Xh = stack_history(env.x.astype(np.float64), HISTORY)[use]
    lag, _ = choose_lag(Xh, {k: y[use] for k, y in Ys.items()}, block[use], np.ones(use.sum(), bool))
    return dict(name=f"{subject}_{stamp}", h=h, cnn=v, Y=Ys[lag], lag=lag, use=use, block=block)


def held_out(sessions, tau, dt=0.05):
    """Leave-one-block-out: Kalman filter on h vs the CNN output, pooled over held-out trial windows."""
    Y, P, Pc = [], [], []
    for i, s in enumerate(sessions):
        for b in np.unique(s["block"]):
            held = s["block"] == b
            rows = [x["use"] & ~held if j == i else x["use"] for j, x in enumerate(sessions)]
            H = np.vstack([x["h"][r] for x, r in zip(sessions, rows)])
            V = np.vstack([x["Y"][r] for x, r in zip(sessions, rows)])
            kf = _KalmanFilter(fit_kalman(H, V, tau_s=tau, dt=dt))
            out = np.array([kf.step(z) for z in s["h"][held]])
            m = s["use"][held]
            Y.append(s["Y"][held][m])
            P.append(out[m])
            Pc.append(s["cnn"][held][m])
    return np.vstack(Y), np.vstack(P), np.vstack(Pc)


def describe(Y, P):
    s = r2(Y, P)
    sp = np.hypot(*Y.T)
    mv = sp > 0.2 * sp.max()
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[mv, 1], P[mv, 0]) - np.arctan2(Y[mv, 1], Y[mv, 0]))))))
    still = sp < 0.01
    return (f"vx {s[0]:6.3f} vy {s[1]:6.3f} ±22.5° {np.mean(ang < 22.5):4.0%} ±45° {np.mean(ang < 45):4.0%} "
            f"speed when the label is 0: {np.median(np.hypot(*P[still].T)):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("sessions", nargs="+", help="kept session folders to fit the Kalman filter on: open-loop "
                    "calibrations and/or closed-loop runs (ReFIT labels)")
    ap.add_argument("--out", help="default: <checkpoint>_lkf.pt")
    ap.add_argument("--fixed-level", type=float, help="build every session's features with the level held here "
                    "(raw RMS), as a closed loop with decoder.fixedLevel (tools/calibration_level.py); default: the "
                    "30 s running level")
    ap.add_argument("--drop-slow", type=float, metavar="S", help="closed-loop sessions: leave out of the fit "
                    "each reach or return that took longer than S seconds or timed out (ReFIT labels assume the "
                    "subject aimed at the goal, which slow segments often did not)")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ckpt.pop("kalman", None)
    model = (RnnDecoder if "rnn_config" in ckpt else CnnDecoder)(ckpt).model  # a GRU: the filter observes its output y
    sessions = []
    for f in args.sessions:
        s = load_session(Path(f).resolve(), model, ckpt, args.checkpoint, args.fixed_level, args.drop_slow)
        sessions.append(s)
        labels = "ReFIT intended velocity" if s["lag"] == "ReFIT" else f"lag {s['lag']} ms"
        print(f"{s['name']}: {s['use'].sum()} labelled windows, {labels}, {s['block'].max() + 1} blocks", flush=True)

    print("\nheld-out blocks (leave-one-block-out over the given sessions):")
    scores = {}
    for tau in TAUS:
        Y, P, Pc = held_out(sessions, tau, ckpt["features"]["step_s"])
        scores[tau] = float(np.mean(r2(Y, P)))
        print(f"  Kalman on h, tau {tau} s: {describe(Y, P)}")
    print(f"  the CNN's own output:   {describe(Y, Pc)}")
    tau = max(scores, key=scores.get)

    H = np.vstack([s["h"][s["use"]] for s in sessions])
    V = np.vstack([s["Y"][s["use"]] for s in sessions])
    kalman = fit_kalman(H, V, tau_s=tau, dt=ckpt["features"]["step_s"])
    kalman["fitted_on"] = {"sessions": [s["name"] for s in sessions], "lags_ms": [s["lag"] for s in sessions],
                           "held_out_mean_r2": scores, "fixed_level": args.fixed_level,
                           "drop_slow_s": args.drop_slow, "dropped": {s["name"]: s.get("dropped", []) for s in sessions}}
    out = args.out or str(Path(args.checkpoint).with_suffix("")) + "_lkf.pt"
    torch.save({**ckpt, "kalman": kalman}, out)
    print(f"\nwrote {out} (tau {tau} s)")
    print(json.dumps({"tau_s": tau, "observed": len(kalman["d"])}))


if __name__ == "__main__":
    main()
