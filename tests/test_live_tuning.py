"""Kalman dynamics in the config (kalmanTau_s, kalmanProcessScale) and live tuning of gain and dynamics."""

import numpy as np
import pytest

from analysis.kalman import fit_kalman
from biogui.modules.center_out.decoder import KalmanDecoder, _KalmanFilter
from biogui.modules.center_out.sources import DecodedSource


def kalman_params(seed=0):
    rng = np.random.default_rng(seed)
    V = rng.normal(0, 0.3, (400, 2))
    Z = np.abs(V) @ rng.normal(size=(2, 5)) + 0.1 * rng.normal(size=(400, 5))
    return fit_kalman(Z, V, tau_s=0.1), Z


def test_config_accepts_and_checks_kalman_fields(testConfig):
    from biogui.modules.center_out.config import validateCenterOutConfig

    closed = {**testConfig, "source": "decoded", "start_ms": 15000, "holdTolerance": 0.12, "reachTimeout_ms": 8000}
    dec = {"path": "decoders/kalman_x.json", "gain": 1.0, "deadZone": 0.1, "smoothing": 1}
    ok, err = validateCenterOutConfig({**closed, "decoder": dec})
    assert ok is not None, err
    ok, err = validateCenterOutConfig({**closed, "decoder": {**dec, "kalmanTau_s": 0.3, "kalmanProcessScale": 2}})
    assert ok is not None and ok["decoder"]["kalmanTau_s"] == 0.3, err
    for bad in ({"kalmanTau_s": 0}, {"kalmanTau_s": 9}, {"kalmanProcessScale": -1}, {"kalmanProcessScale": "x"}):
        assert validateCenterOutConfig({**closed, "decoder": {**dec, **bad}})[0] is None, bad


def test_set_dynamics_sets_A_and_W_from_tau_and_scale():
    params, _ = kalman_params()
    kf = _KalmanFilter(params)
    P0 = np.asarray(params["P0"])
    kf.setDynamics(tau_s=0.4, dt=0.05)
    a = np.exp(-0.05 / 0.4)
    assert np.allclose(kf.A, a * np.eye(4)) and np.allclose(kf.W, (1 - a * a) * P0, atol=1e-9)
    kf.setDynamics(processScale=3.0)
    assert np.allclose(kf.A, a * np.eye(4)) and np.allclose(kf.W, 3 * (1 - a * a) * P0, atol=1e-9)
    assert (kf.tau_s, kf.processScale) == (0.4, 3.0)


def test_unchanged_dynamics_keep_the_trained_filter():
    params, Z = kalman_params()
    a, b = KalmanDecoder(params), KalmanDecoder(params)
    b.setDynamics(None, None)
    assert np.allclose([a.predict(z) for z in Z], [b.predict(z) for z in Z])
    assert b.dynamics == {"tau_s": 0.1, "processScale": 1.0}


def test_more_process_noise_follows_the_observations_more():
    params, Z = kalman_params()
    lo, hi = _KalmanFilter(params), _KalmanFilter(params)
    lo.setDynamics(processScale=0.1)
    hi.setDynamics(processScale=10.0)
    step = np.vstack([np.repeat(Z[:1], 20, 0), np.repeat(Z[1:2] + 5, 3, 0)])  # a jump in the observations
    d_lo = np.diff([lo.step(z) for z in step], axis=0)[20]
    d_hi = np.diff([hi.step(z) for z in step], axis=0)[20]
    assert np.hypot(*d_hi) > np.hypot(*d_lo)


def test_decoded_source_gain_changes_while_running():
    src = DecodedSource(gain=1.0)
    src.setGain(2.0)
    src.setVelocity(0.1, 0.0)
    src.setLive(True)
    src.position(0.0)
    assert src.gain == 2.0 and np.isclose(src.position(1.0)[0], 0.2)


def test_controller_tune_steps_clamps_and_logs(qapp):
    from biogui.modules.center_out import CenterOutController
    from biogui.modules.center_out.controller import TUNING_STEPS

    params, _ = kalman_params()
    module = CenterOutController(fullScreen=False)
    module._source, module._decoder = DecodedSource(gain=1.0), KalmanDecoder(params)
    module._liveFeatures = type("F", (), {"spec": {"step_s": 0.05}})()
    logged = []
    module._logger = type("L", (), {"logTuning": lambda self, *a: logged.append(a[2:])})()
    module.tune("gain", 1)
    module.tune("kalmanTau_s", -1)
    module.tune("kalmanProcessScale", 1)
    assert module._source.gain == pytest.approx(1.1)
    assert module._decoder.dynamics == {"tau_s": pytest.approx(0.08), "processScale": pytest.approx(1.5)}
    assert [n for n, _ in logged] == ["gain", "kalmanTau_s", "kalmanProcessScale"]
    for _ in range(200):
        module.tune("gain", 1)
    assert module._source.gain == TUNING_STEPS["gain"][2]
    assert module.configWidget.tuningBox.isEnabled() and module.configWidget.tuningLabels["gain"].text() == "10"


def test_tuning_ignores_dynamics_for_decoders_without_them(qapp):
    from biogui.modules.center_out import CenterOutController

    module = CenterOutController(fullScreen=False)
    module._source, module._decoder = DecodedSource(gain=1.0), object()
    module.tune("kalmanTau_s", 1)  # no Kalman filter: nothing happens
    assert module.tuningValues() == {"gain": 1.0, "kalmanTau_s": None, "kalmanProcessScale": None}


def test_task_window_keys_request_tuning(qapp, testConfig):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    from biogui.modules.center_out.widget import CenterOutWidget

    w = CenterOutWidget(testConfig, {k: (0.7, 0.0) for k in range(1, 9)})
    got = []
    w.tuneRequested.connect(lambda n, d: got.append((n, d)))
    for key in (Qt.Key_Up, Qt.Key_BracketLeft, Qt.Key_PageDown):
        w.keyPressEvent(QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))
    assert got == [("gain", 1), ("kalmanTau_s", -1), ("kalmanProcessScale", -1)]
