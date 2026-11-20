"""The latent Kalman decoder: a Kalman filter observing a (clench) CNN's last hidden layer."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis.clench_detect import ClenchCNN  # noqa: E402
from analysis.kalman import fit_kalman, latent_states  # noqa: E402

from biogui.modules.center_out.decoder import CnnDecoder, LatentKalmanDecoder, _KalmanFilter, loadDecoder  # noqa: E402

N_CH = 5


def clench_checkpoint(seed=0):
    torch.manual_seed(seed)
    model = ClenchCNN(N_CH).eval()
    return {
        "state_dict": model.state_dict(),
        "cnn_config": model.config,
        "outputs": ["vx", "vy", "clench"],
        "mu": torch.tensor(np.arange(N_CH), dtype=torch.float32),
        "sd": torch.tensor(np.arange(N_CH) + 1.0, dtype=torch.float32),
        "ymu": torch.tensor([0.1, -0.2]),
        "ysd": torch.tensor([0.5, 2.0]),
        "features": {"drop_channels": [1, 3], "channels": [0, 2, 4, 5, 6], "win_s": 0.2, "step_s": 0.05,
                     "causal": True, "running_level_tau_s": 30.0, "log": True, "fs": 1994.0},
        "clench": {"threshold": 0.8, "hold_ms": 100, "rearm_windows": 3},
    }, model


def with_kalman(ck, model, X):
    """Fit the Kalman filter on the hidden layer of X against a made-up velocity."""
    h, v = latent_states(model, ck, X)
    return {**ck, "kalman": fit_kalman(h, v + 0.05 * np.random.default_rng(3).normal(size=v.shape), tau_s=0.2)}


def test_latent_states_reproduce_the_cnn_velocity():
    ck, model = clench_checkpoint()
    X = np.random.default_rng(0).normal(0, 1, (120, N_CH)).astype(np.float32)
    _, v = latent_states(model, ck, X)
    dec = CnnDecoder(ck)
    assert np.allclose(v, [dec.predict(x) for x in X], atol=1e-5)


def test_latent_kalman_streams_like_offline_filtering_and_keeps_the_clench_output():
    ck, model = clench_checkpoint()
    X = np.random.default_rng(1).normal(0, 1, (150, N_CH)).astype(np.float32)
    lk = with_kalman(ck, model, X)
    cnn, latent = CnnDecoder(ck), LatentKalmanDecoder(lk)
    h, _ = latent_states(model, ck, X)
    kf = _KalmanFilter(lk["kalman"])
    offline = np.array([kf.step(z) for z in h])
    streamed, p_cnn, p_latent = [], [], []
    for x in X:
        streamed.append(latent.predict(x))
        cnn.predict(x)
        p_cnn.append(cnn.clench)
        p_latent.append(latent.clench)
    assert np.allclose(streamed, offline, atol=1e-4)
    assert np.allclose(p_cnn, p_latent, atol=1e-6)
    assert latent.clickSettings == ck["clench"] and latent.warm


def test_checkpoint_with_kalman_loads_as_latent_kalman(tmp_path):
    ck, model = clench_checkpoint()
    X = np.random.default_rng(2).normal(0, 1, (100, N_CH)).astype(np.float32)
    path = tmp_path / "cnn_lkf.pt"
    torch.save(with_kalman(ck, model, X), path)
    decoder, live, bundle = loadDecoder(str(path))
    assert isinstance(decoder, LatentKalmanDecoder) and bundle["kind"] == "latent_kalman"
    assert live.inputSize == decoder.inputSize == N_CH


def test_wrong_observation_size_is_refused():
    ck, model = clench_checkpoint()
    X = np.random.default_rng(4).normal(0, 1, (100, N_CH)).astype(np.float32)
    lk = with_kalman(ck, model, X)
    lk["kalman"] = fit_kalman(np.random.default_rng(5).normal(size=(100, 8)), np.zeros((100, 2)) + 0.1)
    with pytest.raises(ValueError):
        LatentKalmanDecoder(lk)


def test_training_filter_equals_the_live_filter():
    """analysis/latent_kalman.TorchKF (differentiable, used in co-training) == decoder._KalmanFilter (live)."""
    from analysis.latent_kalman import TorchKF

    rng = np.random.default_rng(6)
    V = rng.normal(0, 0.3, (300, 2))
    Z = rng.normal(size=(300, 4)) @ rng.normal(size=(4, 6)) + np.abs(V) @ rng.normal(size=(2, 6))
    params = fit_kalman(Z, V, tau_s=0.2)
    tkf = TorchKF(6, "rect", init=params)
    s, eps, _ = tkf(torch.tensor(Z.T[None], dtype=torch.float32))
    live = _KalmanFilter(tkf.numpy_params())
    expected = np.array([live.step(z) for z in Z])
    got = (torch.tensor([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]]) @ s[0]).detach().numpy().T
    assert np.allclose(got, expected, atol=1e-4)
