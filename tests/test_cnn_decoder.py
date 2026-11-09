"""The CNN as a live decoder: one window at a time must equal one pass over the sequence."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis.decoder_quickstart import CNN  # noqa: E402

from biogui.modules.center_out.decoder import CnnDecoder, loadDecoder  # noqa: E402

N_CH = 5


def checkpoint(seed=0):
    torch.manual_seed(seed)
    model = CNN(N_CH).eval()
    return {
        "state_dict": model.state_dict(),
        "cnn_config": model.config,
        "mu": torch.tensor(np.arange(N_CH), dtype=torch.float32),
        "sd": torch.tensor(np.arange(N_CH) + 1.0, dtype=torch.float32),
        "ymu": torch.tensor([0.1, -0.2]),
        "ysd": torch.tensor([0.5, 2.0]),
        "features": {"drop_channels": [1, 3], "channels": [0, 2, 4, 5, 6], "win_s": 0.2, "step_s": 0.05, "causal": True,
                     "running_level_tau_s": 30.0, "log": True, "start_scale": 0.02, "fs": 1994.0},
        "labels": {"kind": "planned cursor velocity (vx, vy)", "lag_ms": 250},
        "training": {"session": "fake", "blocks": [2], "epochs": 1, "crop": 8, "seed": 0, "git_commit": "x",
                     "cv_scores": {}},
    }, model


def full_pass(ck, model, X):
    x = torch.tensor((X - ck["mu"].numpy()) / ck["sd"].numpy(), dtype=torch.float32).T[None]
    with torch.no_grad():
        out = model(x)[0].T.numpy()
    return out * ck["ysd"].numpy() + ck["ymu"].numpy()


def test_streaming_equals_one_pass_over_the_sequence():
    ck, model = checkpoint()
    X = np.random.default_rng(0).normal(0, 1, (200, N_CH)).astype(np.float32)
    decoder = CnnDecoder(ck)
    assert decoder.receptive == 31  # 1 + 2 * (1 + 2 + 4 + 8)
    streamed = np.array([decoder.predict(x) for x in X])
    assert np.allclose(streamed, full_pass(ck, model, X), atol=1e-5)


def test_is_causal():
    ck, _ = checkpoint()
    X = np.random.default_rng(1).normal(0, 1, (80, N_CH)).astype(np.float32)
    a, b = CnnDecoder(ck), CnnDecoder(ck)
    Y = X.copy()
    Y[60:] += 10
    va = np.array([a.predict(x) for x in X])
    vb = np.array([b.predict(x) for x in Y])
    assert np.array_equal(va[:60], vb[:60])
    assert not np.allclose(va[60:], vb[60:])


def test_checkpoint_loads_as_a_decoder_with_matching_features(tmp_path):
    ck, _ = checkpoint()
    path = tmp_path / "cnn.pt"
    torch.save(ck, path)
    decoder, live, bundle = loadDecoder(str(path))
    assert isinstance(decoder, CnnDecoder) and bundle["kind"] == "cnn"
    assert live.channels == [0, 2, 4, 5, 6] and live.spec["log_inputs"] and live.spec["history"] == 0
    assert decoder.inputSize == live.inputSize == N_CH


def test_old_checkpoint_keeps_the_default_filter_and_no_ratios(tmp_path):
    ck, _ = checkpoint()
    path = tmp_path / "cnn.pt"
    torch.save(ck, path)
    _, live, _ = loadDecoder(str(path))
    assert live.spec["highpass_hz"] == 20.0 and live.spec["lowpass_hz"] is None
    assert live.spec["n_harmonics"] == 8 and not live.spec["ratios"]


def test_checkpoint_filter_and_ratio_settings_reach_the_live_features(tmp_path):
    ck, _ = checkpoint()
    ck["features"].update(highpass_hz=100.0, lowpass_hz=500.0, notch_hz=60.0, n_harmonics=16, ratios=True)
    path = tmp_path / "cnn.pt"
    torch.save(ck, path)
    _, live, _ = loadDecoder(str(path))
    assert live.spec["highpass_hz"] == 100.0 and live.spec["lowpass_hz"] == 500.0
    assert live.spec["n_harmonics"] == 16 and live.spec["ratios"]
    # high-pass, low-pass, and 16 notches (all below Nyquist at 1994 Hz)
    assert live._sos.shape[0] == 2 + 2 + 16


def test_bad_checkpoint_is_refused(tmp_path):
    path = tmp_path / "bad.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        loadDecoder(str(path))
