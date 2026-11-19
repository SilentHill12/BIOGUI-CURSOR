"""
Train a placeholder decoder (ridge) from a kept open-loop session, for testing the
closed-loop framework. Not meant to be a good decoder.

    python tools/align_session.py sessions/subject1_newcoords/<stamp>
    python tools/train_placeholder_decoder.py sessions/subject1_newcoords/<stamp> --drop-channels 2 6 7 --out decoders/placeholder_subject1.json

The features come from biogui/modules/center_out/live_features.py, the code the live
decoder runs, with the EMG fed in packet by packet as it was recorded. Labels are the
planned cursor velocity at (window time - lag), during trials only. Prints a
leave-one-block-out R^2 as a rough check.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from align_session import findSessionFiles  # noqa: E402
from check_trigger_alignment import readBio  # noqa: E402

from biogui.modules.center_out.live_features import LiveFeatures  # noqa: E402


def packets(bio: dict):
    """The recording's packets, as BIOGUI delivered them: (emg, ts, acq_ts)."""
    emg, ts = bio["signals"]["emg"]["data"], bio["signals"]["ts"]["data"]
    n = len(bio["acq_ts"])
    spp, bpp = emg.shape[0] // n, ts.shape[0] // n
    for i in range(n):
        yield emg[i * spp : (i + 1) * spp], ts[i * bpp : (i + 1) * bpp], float(bio["acq_ts"][i])


def session_features(bio: dict, channels: list[int], spec: dict, offset_s: float, wall0: float, start_s: float):
    """Decoder inputs and their task times, calibrating on the START screen as live."""
    live = LiveFeatures(channels, spec)
    X, T = [], []
    for emg, ts, _ in packets(bio):
        if float(ts[0, 0]) / 1e6 + offset_s - wall0 >= start_s:
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                X.append(w.x)
                T.append(w.device_ts_us / 1e6 + offset_s - wall0)
    return np.array(X), np.array(T), live


def ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (2 x nInputs) and intercept."""
    mx, my = X.mean(0), Y.mean(0)
    Xc = X - mx
    coef = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (Y - my)).T
    return coef, my - coef @ mx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="kept session folder, sessions/<subject>/<stamp>")
    ap.add_argument("--drop-channels", type=int, nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lag-ms", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--aligned-dir", default=str(REPO / "Data" / "aligned"))
    args = ap.parse_args()

    folder = Path(args.folder).resolve()
    subject, stamp = folder.parent.name, folder.name
    jsonPath, _, bioPath = findSessionFiles(str(folder))
    alignedPath = Path(args.aligned_dir) / f"{subject}_{stamp}_aligned.npz"
    if not alignedPath.exists():
        sys.exit(f"{alignedPath} not found; run tools/align_session.py {args.folder} first")
    with open(jsonPath, encoding="utf-8") as f:
        session = json.load(f)
    d = np.load(alignedPath)
    meta = json.loads(str(d["meta"]))
    bio = readBio(bioPath)

    nCh = bio["signals"]["emg"]["nCh"]
    channels = [c for c in range(nCh) if c not in set(args.drop_channels)]
    spec = {"fs": meta["fs_estimated"]}
    X, T, live = session_features(bio, channels, spec, meta["headset_to_host_offset_s"], meta["taskStart_wall_s"],
                                  session["config"]["start_ms"] / 1000)

    # Velocity labels from the planned path; trials only
    tAll = d["t_task"]
    planned = np.nan_to_num(np.column_stack([d["planned_x"], d["planned_y"]]), nan=0.0)
    lag, h = args.lag_ms / 1000, 0.025
    Y = np.column_stack([
        (np.interp(T - lag + h, tAll, planned[:, i]) - np.interp(T - lag - h, tAll, planned[:, i])) / (2 * h)
        for i in (0, 1)
    ])
    idx = np.clip(np.searchsorted(tAll, T), 0, len(tAll) - 1)
    m = d["kind"][idx] == 2
    X, Y, block = X[m], Y[m], (d["trial"][idx][m] - 1) // 8

    Yhat = np.zeros_like(Y)
    for b in np.unique(block):
        coef, icpt = ridge_fit(X[block != b], Y[block != b], args.alpha)
        Yhat[block == b] = X[block == b] @ coef.T + icpt
    r2 = 1 - ((Y - Yhat) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    coef, icpt = ridge_fit(X, Y, args.alpha)

    bundle = {
        "kind": "linear",
        "channels": channels,
        "features": spec,
        "coef": coef.tolist(),
        "intercept": icpt.tolist(),
        "trained_on": {"subject": subject, "stamp": stamp, "lag_ms": args.lag_ms, "alpha": args.alpha,
                       "note": "placeholder for testing the framework", "cv_r2_vx_vy": r2.tolist()},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=1)
    print(f"{subject} {stamp}: {len(X)} trial windows, {len(channels)} channels {channels}, "
          f"global scale {live.scale:.4f}")
    print(f"  leave-one-block-out R^2: vx {r2[0]:.3f}, vy {r2[1]:.3f} (lag {args.lag_ms} ms)")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
