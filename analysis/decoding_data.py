"""
Decoding data for one aligned session, prepared exactly as velocity_models.py does,
so any decoder can be trained and scored on the same windows, features and labels.

    from analysis.decoding_data import load_decoding_data, choose_lag
    data = load_decoding_data("Data/aligned/subject0_<stamp>_aligned.npz", drop_channels=[2, 6, 7])
    X = data.features["env"]             # (n, 13), trial windows only
    kin = data.kinematics(0.3)           # (n, 4) planned [x, y, vx, vy] at t - 300 ms
    data.blocks, data.trials             # cross-validation groups, segments

Features (causal; see velocity_models.py): 200 ms trailing RMS every 50 ms, divided by
the START-screen scale and the 30 s running level ("env"); its log standardized with
ONE mean and ONE std over all channels ("logenv"); each with the 3 previous windows
appended ("env_hist", "logenv_hist"). Rows are the trial windows (kind 2), without
trial block 1 unless include_block1, in time order.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.causal_check import running_level, velocity  # noqa: E402
from analysis.common import ALPHAS, r2  # noqa: E402
from analysis.features import KIND_TRIAL, Envelopes, compute_envelopes  # noqa: E402
from analysis.velocity_models import HISTORY, stack_history  # noqa: E402

LEVEL_TAU_S = 30.0
DEFAULT_LAGS_MS = list(range(150, 551, 50))


@dataclass
class DecodingData:
    env: Envelopes
    mask: np.ndarray  # (nWin,) which windows are used
    features: dict  # name -> (n, nFeatures), rows = used windows
    blocks: np.ndarray  # (n,) trial block, 0-based
    trials: np.ndarray
    target: np.ndarray
    phase: np.ndarray
    t_task: np.ndarray
    log_mean: float  # constants of the "logenv" standardization (needed at run time)
    log_std: float
    _cache: dict = field(default_factory=dict, repr=False)

    def velocity(self, lag_s: float) -> np.ndarray:
        """Planned (vx, vy) at t - lag_s, (n, 2): the labels of velocity_models.py."""
        key = ("v", lag_s)
        if key not in self._cache:
            self._cache[key] = velocity(self.env, lag_s)[self.mask][:, :2]
        return self._cache[key]

    def kinematics(self, lag_s: float) -> np.ndarray:
        """Planned [x, y, vx, vy] at t - lag_s, (n, 4)."""
        return np.column_stack([self.env.labels(lag_s)[self.mask], self.velocity(lag_s)])


def load_decoding_data(aligned: str, drop_channels=(), include_block1: bool = False) -> DecodingData:
    env = compute_envelopes(aligned, list(drop_channels), win_s=0.2, causal=True)
    Fenv = env.rms / running_level(env, LEVEL_TAU_S)[:, None]
    logF = np.log(Fenv)
    mu, sd = float(logF.mean()), float(logF.std())
    logF = (logF - mu) / sd
    m = (env.kind == KIND_TRIAL) & (include_block1 | (env.block != 0))
    feats = {
        "env": Fenv[m],
        "logenv": logF[m],
        "env_hist": stack_history(Fenv, HISTORY)[m],
        "logenv_hist": stack_history(logF, HISTORY)[m],
    }
    return DecodingData(env=env, mask=m, features=feats, blocks=env.block[m], trials=env.trial[m],
                        target=env.target[m], phase=env.phase[m], t_task=env.t_task[m], log_mean=mu, log_std=sd)


def choose_lag(X: np.ndarray, Ys: dict, blocks: np.ndarray, tr: np.ndarray):
    """
    Lag (key of Ys) with the best ridge R^2 inside the training rows tr, by
    leave-one-block-out over their blocks. Same rule as the choose_lag closure in
    velocity_models.main (duplicated there; that one cannot be imported).
    """
    trIdx = np.nonzero(tr)[0]
    best, bestS = None, -np.inf
    for lag, Y in Ys.items():
        pred = np.full((tr.sum(), 2), np.nan)
        for b2 in np.unique(blocks[tr]):
            a, c = trIdx[blocks[tr] != b2], blocks[tr] == b2
            pred[c] = RidgeCV(alphas=ALPHAS).fit(X[a], Y[a]).predict(X[trIdx[c]])
        s = np.mean(r2(Y[tr], pred))
        if s > bestS:
            best, bestS = lag, s
    return best
