"""decoder.fixedLevel: the running level held at a calibration's value instead of the 30 s average."""

import numpy as np
import pytest

from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.live_features import LiveFeatures

FS = 1994.0
SPEC = {"fs": FS, "log_inputs": True, "ratios": True, "level_input": True}


def stream(sig, perPacket=200):
    period = 5 / FS * 1e6
    for a in [0] + list(range(1000, len(sig), perPacket)):
        n = 1000 if a == 0 else perPacket
        emg = sig[a:a + n]
        yield a, emg, (a // 5 + np.arange(len(emg) // 5)) * period


def run(live, sig):
    X, L = [], []
    for a, emg, ts in stream(sig):
        if a >= 6000:  # calibrate on the first 3 s (rest)
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                X.append(w.x)
                L.append(live.rawLevel)
    return np.array(X), np.array(L)


def effortSignal(seed=0):
    """3 s of rest, then 60 s of sustained effort 5x louder."""
    rng = np.random.default_rng(seed)
    n = int(63 * FS) // 1000 * 1000
    sig = rng.normal(size=(n, 3)) * [1, 2, 3]
    sig[int(3 * FS):] *= 5
    return sig


def test_running_level_climbs_with_effort_but_the_fixed_one_does_not():
    sig = effortSignal()
    running = LiveFeatures([0, 1, 2], SPEC)
    Xr, Lr = run(running, sig)
    fixed = LiveFeatures([0, 1, 2], SPEC)
    fixed.setFixedLevel(4.0)
    Xf, Lf = run(fixed, sig)
    assert Lr[-1] > 2 * Lr[0]  # the 30 s average follows the effort
    assert np.allclose(Lf, 4.0)  # held
    assert Xr[-1, 3] < Xr[40, 3] - 0.5  # running: the loudness input sinks during the same effort
    assert abs(Xf[-1, 3] - Xf[40, 3]) < 0.2  # fixed: it stays
    assert np.allclose(Xr[:, :3], Xf[:, :3], atol=1e-9)  # channel ratios are the same either way
    assert fixed.spec["fixed_level"] == 4.0  # recorded with the features in the session file


def test_fixed_level_must_be_positive_and_set_before_calibration():
    live = LiveFeatures([0, 1, 2], SPEC)
    with pytest.raises(ValueError):
        live.setFixedLevel(0)
    run(live, effortSignal()[: 8 * 1000])
    with pytest.raises(ValueError):
        live.setFixedLevel(1.0)


BASE = {
    "task": "center_out_8", "nTrials": 8, "nTargets": 8, "radius": 0.7, "targetSize": 0.12, "cursorSize": 0.06,
    "phases_ms": {"holdCenter": 1000, "cue": 500, "moveOut": 2000, "holdTarget": 500, "clench": 1500, "moveBack": 2000,
                  "holdEnd": 500},
    "rest_ms": 2000, "start_ms": 15000, "seed": None, "source": "decoded", "holdTolerance": 0.12,
    "reachTimeout_ms": 8000,
}


@pytest.mark.parametrize("value, ok", [(0.05, True), (0, False), (-1, False), ("x", False)])
def test_config_accepts_a_positive_fixed_level(value, ok):
    cfg = {**BASE, "decoder": {"path": "models/x.pt", "gain": 1, "deadZone": 0.1, "smoothing": 1, "fixedLevel": value}}
    out, err = validateCenterOutConfig(cfg)
    assert (out is not None) == ok, err
