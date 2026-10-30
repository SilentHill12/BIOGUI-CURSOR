"""Small helpers shared by the analysis scripts."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV

ALPHAS = np.logspace(-3, 3, 13)


def r2(y, yhat):
    """R^2 per column."""
    ss_res = np.sum((y - yhat) ** 2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return 1 - ss_res / ss_tot


def ridge(Xtr, Ytr, groups):
    """Ridge with alpha chosen by leave-one-group-out (block) inside the training data."""
    splits = [(np.nonzero(groups != g)[0], np.nonzero(groups == g)[0]) for g in np.unique(groups)]
    return RidgeCV(alphas=ALPHAS, cv=splits).fit(Xtr, Ytr)
