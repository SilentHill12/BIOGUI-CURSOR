"""
Fitting the Kalman filter decoder that runs live as the "kalman" decoder kind
(biogui/modules/center_out/decoder.py, KalmanDecoder). Pure numpy.

Matrix convention (much of the literature swaps Q and W):
  A  state transition                      s_k = A s_{k-1} + w,   w ~ N(0, W)
  W  state transition noise covariance
  C  state -> observation                  z_k = C s_k + d + q,   q ~ N(0, Q)
  Q  observation noise covariance

State: the cursor velocity split into its positive and negative parts,
s = (vx+, vx-, vy+, vy-), vx+ = max(vx, 0) and so on, read out as v = R s with
R = [[1, -1, 0, 0], [0, 0, 1, -1]]. A tongue EMG channel that is active for one direction
is near rest for the opposite one (not below it), and overall activity grows with speed;
the rectified state lets a linear C describe both, where C acting on (vx, vy) cannot
(on subject0's open-loop data it explains several times more of the EMG variance).
The filter clips the four parts at 0 after each update.

Fitting (training windows with planned or intended velocity labels):
  C, d, Q   least squares of the features on the state, and the residual covariance;
  A, W      a memory of tau seconds: A = a I, W = (1 - a^2) cov(s), a = exp(-dt / tau).
            A and W fitted to the scripted cursor path instead give a ~13 s memory (the path
            is too smooth), which makes the filter lag and drift; a short memory decodes better.
  P0        cov(s), the uncertainty when the filter starts.

    bundle = fit_kalman(Z, V, tau_s=0.2, dt=0.05)   # Z (n, nInputs) features, V (n, 2) velocity labels

The same fit on a CNN's last hidden layer (latent_states) gives the "latent Kalman" decoder
(tools/train_latent_kalman.py, LatentKalmanDecoder in decoder.py).
"""

from __future__ import annotations

import numpy as np

READOUT = [[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]]


def rect_state(V: np.ndarray) -> np.ndarray:
    """(n, 2) velocity -> (n, 4) state (vx+, vx-, vy+, vy-)."""
    vx, vy = np.asarray(V, float).T
    return np.column_stack([np.maximum(vx, 0), np.maximum(-vx, 0), np.maximum(vy, 0), np.maximum(-vy, 0)])


def fit_kalman(Z: np.ndarray, V: np.ndarray, tau_s: float = 0.2, dt: float = 0.05) -> dict:
    """
    The decoder parameters of a "kalman" decoder file (without channels and features).

    Parameters
    ----------
    Z : (n, nInputs) features of the training windows
    V : (n, 2) velocity labels of the same windows
    tau_s : memory of the state dynamics, s
    dt : time between windows, s
    """
    Z, S = np.asarray(Z, float), rect_state(V)
    X = np.column_stack([S, np.ones(len(S))])
    B = np.linalg.lstsq(X, Z, rcond=None)[0]
    R = Z - X @ B
    a = float(np.exp(-dt / tau_s))
    cov = np.cov(S.T)
    m = S.shape[1]
    Q = R.T @ R / len(R)
    Q += 1e-6 * np.trace(Q) / len(Q) * np.eye(len(Q))  # keeps Q invertible when the features are rank-deficient
    return {
        "A": (a * np.eye(m)).tolist(),
        "W": ((1 - a * a) * cov + 1e-9 * np.eye(m)).tolist(),
        "C": B[:-1].T.tolist(),
        "d": B[-1].tolist(),
        "Q": Q.tolist(),
        "P0": (cov + 1e-9 * np.eye(m)).tolist(),
        "readout": READOUT,
        "clip": [0, 1, 2, 3],
        "tau_s": tau_s,
    }


def latent_states(model, ckpt: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    A CNN checkpoint's last hidden layer (a recurrent checkpoint's recurrent output) and its velocity
    output for one causal pass over the feature windows X (T, nInputs), standardized with the
    checkpoint's mu / sd as live. Returns h (T, nHidden) and velocity (T, 2).
    """
    import torch

    mu, sd = (np.asarray(ckpt[k], dtype=np.float32).ravel() for k in ("mu", "sd"))
    x = torch.tensor(((X - mu) / sd).T[None], dtype=torch.float32)
    with torch.no_grad():
        h = model.inp(x)
        for blk in model.blocks:
            h = h + blk(h)
        if hasattr(model, "rnn"):  # recurrent checkpoint (analysis/recurrent.py): its recurrent output y
            e = h.transpose(1, 2)
            y, _ = model.rnn(e)
            out = model.readout(y, e)[0, :, :2].numpy()
            h = y.transpose(1, 2)
        else:
            out = model.out(h)[0, :2].numpy().T
    ysd, ymu = (np.asarray(ckpt[k], dtype=np.float64).ravel() for k in ("ysd", "ymu"))
    return h[0].numpy().T.astype(np.float64), out * ysd + ymu


def is_closed_loop(folder) -> bool:
    """A kept session recorded in closed loop (its config's source is "decoded")."""
    import glob
    import json
    from pathlib import Path

    path = glob.glob(str(Path(folder) / "*_cursor_session_*.json"))
    return bool(path) and json.load(open(path[0], encoding="utf-8"))["config"]["source"] == "decoded"


def refit_session(folder, cache_dir=None) -> dict:
    """
    A kept closed-loop session with ReFIT-style intended-velocity labels, built by the team's
    analysis/eight_target.prep_closed (cached): for each window the decoder logged, the live inputs
    "X" (log channel ratios + level; exp(ratio + level) gives the linear envelopes), "Yrefit" (the
    logged decoder speed pointed from the cursor to the goal while the cursor is outside it, the
    target on the way out and the centre on the way back; 0 in holds, cue, clench and rest), "mv"
    (windows after START), "seg" (blocks of 8 trials), "trial", "phase", "wall" (t_wall of the logged
    decoder row) and more.
    """
    from pathlib import Path

    import analysis.eight_target as et

    folder = Path(folder).resolve()
    cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[1] / "Data" / "refit"
    key = f"{folder.parent.name}_{folder.name}"
    path = cache_dir / "cache" / f"{key}.npz"
    if not path.exists():
        (cache_dir / "cache").mkdir(parents=True, exist_ok=True)
        saved = et.OUT, et.CLOSED
        et.OUT, et.CLOSED = cache_dir, {key: str(folder)}
        try:
            et.prep_closed(key)
        finally:
            et.OUT, et.CLOSED = saved
    return dict(np.load(path))
