"""The "kalman" decoder kind, its fitting (analysis/kalman.py), and the linear live features it uses."""

import json

import numpy as np
import pytest

from analysis.kalman import READOUT, fit_kalman, rect_state
from biogui.modules.center_out.decoder import KalmanDecoder, loadDecoder
from biogui.modules.center_out.live_features import LiveFeatures

DT = 0.05


def synthetic(n_trials=40, seed=0):
    """Velocity bursts in 4 directions; 6 'channels' respond one-sidedly (only to one direction)."""
    rng = np.random.default_rng(seed)
    V = []
    for k in range(n_trials):
        ang = (k % 4) * np.pi / 2
        bell = np.sin(np.linspace(0, np.pi, 40)) * 0.6
        V.append(np.vstack([np.zeros((20, 2)), np.column_stack([bell * np.cos(ang), bell * np.sin(ang)]),
                            np.zeros((20, 2))]))
    V = np.vstack(V)
    S = rect_state(V)
    G = rng.uniform(0.5, 1.5, (6, 4)) * (rng.uniform(size=(6, 4)) > 0.4)
    Z = 1.0 + S @ G.T + 0.05 * rng.standard_normal((len(V), 6))
    return Z, V


def test_fit_and_filter_track_velocity():
    Z, V = synthetic()
    kf = KalmanDecoder(fit_kalman(Z, V, tau_s=0.2, dt=DT))
    P = np.array([kf.predict(z) for z in Z])
    err, var = ((P - V) ** 2).sum(), ((V - V.mean(0)) ** 2).sum()
    assert 1 - err / var > 0.8
    assert (kf.s >= 0).all()  # rectified parts clipped at 0
    assert np.allclose(kf.readout, READOUT)


def test_memory_and_reset():
    Z, V = synthetic()
    bundle = fit_kalman(Z, V, tau_s=0.2, dt=DT)
    assert np.allclose(np.diag(bundle["A"]), np.exp(-DT / 0.2))
    kf = KalmanDecoder(bundle)
    for z in Z[:200]:
        kf.predict(z)
    kf.reset()
    assert np.allclose(kf.s, 0) and np.allclose(kf.P, bundle["P0"])
    fresh = KalmanDecoder(bundle)
    assert np.allclose([kf.predict(z) for z in Z[:50]], [fresh.predict(z) for z in Z[:50]])


def test_inconsistent_matrices_rejected():
    Z, V = synthetic()
    bundle = fit_kalman(Z, V)
    bundle["C"] = np.asarray(bundle["C"])[:, :3].tolist()
    with pytest.raises(ValueError):
        KalmanDecoder(bundle)


def test_decoder_file_round_trip(tmp_path):
    Z, V = synthetic()
    channels = [0, 1, 3, 4, 5, 8]
    bundle = {"kind": "kalman", "channels": channels,
              "features": {"fs": 1994.6, "log_inputs": False}, **fit_kalman(Z, V)}
    path = tmp_path / "kf.json"
    path.write_text(json.dumps(bundle))
    decoder, features, loaded = loadDecoder(str(path))
    assert decoder.kind == "kalman" and features.inputSize == len(channels) and loaded["channels"] == channels
    direct = KalmanDecoder(bundle)
    assert np.allclose([decoder.predict(z) for z in Z[:100]], [direct.predict(z) for z in Z[:100]])


def test_linear_live_features_equal_exp_of_log_ratio_plus_level():
    """tools/train_linear_decoders.py trains on exp(log ratios + level); live, the decoder gets log_inputs=False."""
    rng = np.random.default_rng(1)
    channels = [0, 1, 3, 4]
    lin = LiveFeatures(channels, {"fs": 2000.0, "log_inputs": False})
    log = LiveFeatures(channels, {"fs": 2000.0, "log_inputs": True, "ratios": True, "level_input": True})
    out_lin, out_log = [], []
    t0 = 1_000_000.0
    for p in range(60):
        emg = rng.standard_normal((200, 6)) * (1 + (p % 10 > 6) * 3)  # quiet, then bursts
        ts = (t0 + (p * 40 + np.arange(40)) * 2500.0)[:, None]
        if p == 30:
            lin.finishCalibration()
            log.finishCalibration()
        out_lin += [w.x for w in lin.process(emg, ts) if w.x is not None]
        out_log += [w.x for w in log.process(emg, ts) if w.x is not None]
    X = np.array(out_log)
    assert len(out_lin) == len(out_log) > 20
    assert np.allclose(np.array(out_lin), np.exp(X[:, :-1] + X[:, -1:]))
