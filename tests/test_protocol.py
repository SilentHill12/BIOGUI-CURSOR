"""Evaluation protocol fixes: live inputs pass through unchanged, and nested click thresholds."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from analysis.decoder_quickstart import logInputs  # noqa: E402
from analysis.live_envelopes import LiveEnvelopes  # noqa: E402
from analysis.protocol import choose_lag  # noqa: E402


def liveEnv(ratios=True, level=True, n=50, c=4):
    rng = np.random.default_rng(0)
    z = np.zeros(n)
    return LiveEnvelopes(
        rms=rng.random((n, c)) + 0.1, t_task=np.arange(n) * 0.05, kind=z, trial=z, target=z, phase=z,
        channels=list(range(c)), scale=1.0, fs=1994.0, win_s=0.2, step_s=0.05, _t_samples=np.arange(10.0),
        _planned=np.zeros((10, 2)), x=rng.normal(size=(n, c + level)),
        spec={"ratios": ratios, "level_input": ratios and level, "level_tau_s": 30.0},
    )


def test_log_inputs_return_the_live_codes_inputs_unchanged():
    env = liveEnv()
    assert logInputs(env, ratios=True, level=True) is env.x


def test_log_inputs_refuse_live_envelopes_built_with_other_settings():
    with pytest.raises(ValueError):
        logInputs(liveEnv(ratios=True, level=True), ratios=True, level=False)
    with pytest.raises(ValueError):
        logInputs(liveEnv(ratios=False, level=False), ratios=True, level=True)


def test_choose_lag_finds_the_lag_the_inputs_encode_and_uses_only_training_rows():
    rng = np.random.default_rng(1)
    n = 800
    v = rng.normal(size=(n + 40, 2))
    X = v[20:20 + n] + 0.05 * rng.normal(size=(n, 2))  # inputs = labels at lag index 20
    Ys = {k: v[20 + (k - 20):20 + (k - 20) + n] for k in (10, 20, 30)}
    blocks = np.repeat(np.arange(4), n // 4)
    lag, table = choose_lag(X, Ys, blocks, blocks != 3)
    assert lag == 20 and table[20] > 0.9
    # scrambling the held-out block's labels changes nothing
    Ys2 = {k: y.copy() for k, y in Ys.items()}
    for y in Ys2.values():
        y[blocks == 3] = rng.normal(size=((blocks == 3).sum(), 2))
    assert choose_lag(X, Ys2, blocks, blocks != 3)[1] == table


def test_nested_click_threshold_is_chosen_without_the_scored_block():
    from analysis.clench_detect import bestThreshold, nestedThresholdScores

    nB, per = 4, 200
    n = nB * per
    t = np.arange(n) * 0.05
    seg = np.repeat(np.arange(nB), per)
    env = SimpleNamespace(t_task=t, kind=np.full(n, 3), phase=np.zeros(n), target=np.zeros(n), trial=np.zeros(n),
                          step_s=0.05)
    rng = np.random.default_rng(2)
    p = rng.random(n) * 0.5
    bursts = []
    for b in range(nB):
        for k in (40, 120):
            i = b * per + k
            p[i:i + 10] = 0.95
            bursts.append((t[i] - 0.3, t[i], t[i + 9]))
    p[3 * per + 150: 3 * per + 160] = 0.75  # a near-miss only in block 3
    res = nestedThresholdScores(env, seg, list(range(nB)), p, bursts, holdN=0)
    for b in range(nB):
        assert res["thresholds_chosen"][b] == bestThreshold(env, seg, [k for k in range(nB) if k != b], p, bursts, 0)
    assert res["hits"] == 2 * nB
