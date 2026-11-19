"""
Shared evaluation protocol for the decoder scripts, so every model is scored the same way:

- features: `load_envelopes(..., features="live")` builds them with the live decoder's code
  (analysis/live_envelopes.py); "offline" keeps features.compute_envelopes (causal), for
  comparison only;
- label lag: `choose_lag` picks it inside the training blocks only (leave-one-block-out
  ridge on log envelopes + 3 previous windows), so the held-out block never decides it;
- blocks: all blocks, block 1 included, for every model.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV

from analysis.causal_check import velocity
from analysis.common import ALPHAS, r2
from analysis.features import compute_envelopes
from analysis.live_envelopes import live_envelopes

DEFAULT_LAGS_MS = list(range(150, 901, 50))


def load_envelopes(aligned: str, drop_channels=(), features: str = "live", ratios: bool = False,
                   level: bool = False, highpass_hz: float = 20.0, lowpass_hz: float | None = None,
                   n_harmonics: int = 8, win_s: float = 0.2):
    """Causal envelopes from the live code (default) or from compute_envelopes."""
    if features == "live":
        return live_envelopes(aligned, drop_channels, win_s=win_s, highpass_hz=highpass_hz, lowpass_hz=lowpass_hz,
                              n_harmonics=n_harmonics, ratios=ratios, level_input=ratios and level)
    if features == "offline":
        return compute_envelopes(aligned, drop_channels, win_s=win_s, causal=True, highpass_hz=highpass_hz,
                                 n_harmonics=n_harmonics, lowpass_hz=lowpass_hz)
    raise ValueError(f"features must be 'live' or 'offline', not {features!r}")


def lag_labels(env, lags_ms) -> dict[int, np.ndarray]:
    """Planned (vx, vy) at window time minus each lag, for every window."""
    return {lag: velocity(env, lag / 1000)[:, :2] for lag in lags_ms}


def choose_lag(Xh: np.ndarray, Ys: dict[int, np.ndarray], blocks: np.ndarray, train: np.ndarray) -> tuple[int, dict]:
    """
    Lag whose labels ridge decodes best inside the training rows (leave-one-block-out over
    the training blocks). Xh: (n, nIn) inputs (log envelopes + history), Ys[lag]: (n, 2),
    blocks: (n,), train: (n,) bool. Returns (lag, {lag: mean R^2}).
    """
    idx = np.nonzero(train)[0]
    b = blocks[idx]
    table = {}
    for lag, Y in Ys.items():
        pred = np.empty((len(idx), 2))
        for g in np.unique(b):
            fit, val = idx[b != g], b == g
            pred[val] = RidgeCV(alphas=ALPHAS).fit(Xh[fit], Y[fit]).predict(Xh[idx[val]])
        table[lag] = float(np.mean(r2(Y[idx], pred)))
    return max(table, key=table.get), table
