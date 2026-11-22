"""RnnDecoder (decoder.py): a recurrent checkpoint stepped one window at a time equals one pass over the sequence."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis.recurrent import RecurrentDecoder  # noqa: E402
from biogui.modules.center_out.decoder import RnnDecoder, loadDecoder  # noqa: E402


def checkpoint(nCh=6, **kw):
    torch.manual_seed(0)
    model = RecurrentDecoder(nCh, nHidden=16, nProj=8, **kw).eval()
    rng = np.random.default_rng(0)
    f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return model, {
        "state_dict": model.state_dict(), "rnn_config": model.config, "outputs": ["vx", "vy", "clench"],
        "mu": f(rng.normal(size=nCh)), "sd": f(rng.uniform(0.5, 2, nCh)), "ymu": f([0.01, -0.02]),
        "ysd": f([0.3, 0.4]), "clench": {"threshold": 0.8, "hold_ms": 100, "rearm_windows": 4},
        "features": {"channels": list(range(nCh)), "fs": 2000.0, "win_s": 0.2, "step_s": 0.05,
                     "running_level_tau_s": 30.0, "log": True},
    }


@pytest.mark.parametrize("kw", [{}, {"cell": "lstm"}, {"convDilations": (1, 2)}, {"skip": True},
                                {"skip": True, "convDilations": (1, 2)}])
def test_stepwise_equals_one_pass(kw):
    model, ck = checkpoint(**kw)
    X = np.random.default_rng(1).normal(size=(60, 6))
    dec = RnnDecoder(ck)
    steps, clench = [], []
    for x in X:
        steps.append(dec.predict(x))
        clench.append(dec.clench)
    z = (X - ck["mu"].numpy()) / ck["sd"].numpy()
    with torch.no_grad():
        o = model(torch.tensor(z.T[None], dtype=torch.float32))[0].numpy()
    assert np.allclose(steps, o[:2].T * ck["ysd"].numpy() + ck["ymu"].numpy(), atol=1e-5)
    assert np.allclose(clench, 1 / (1 + np.exp(-o[2])), atol=1e-5)


def test_reset_and_warm_up():
    _, ck = checkpoint(convDilations=(1, 2))
    X = np.random.default_rng(2).normal(size=(30, 6))
    dec = RnnDecoder(ck)
    first = [dec.predict(x) for x in X]
    assert dec.warm
    dec.reset()
    assert not dec.warm
    assert np.allclose([dec.predict(x) for x in X], first)
    dec.reset()
    for i in range(RnnDecoder.WARM_WINDOWS - 1):
        dec.predict(X[i])
    assert not dec.warm
    dec.predict(X[0])
    assert dec.warm


def test_load_checkpoint_file(tmp_path):
    _, ck = checkpoint()
    path = tmp_path / "rnn.pt"
    torch.save(ck, path)
    decoder, features, bundle = loadDecoder(str(path))
    assert decoder.kind == "rnn" and bundle["kind"] == "rnn" and decoder.clickSettings["threshold"] == 0.8
    assert features.inputSize == decoder.inputSize == 6


def test_latent_kalman_on_the_recurrent_output(tmp_path):
    """A recurrent checkpoint with a "kalman" entry: the filter observes y, as analysis/kalman.latent_states gives it."""
    from analysis.kalman import fit_kalman, latent_states
    from biogui.modules.center_out.decoder import RnnLatentKalmanDecoder, _KalmanFilter

    model, ck = checkpoint(convDilations=(1, 2))
    X = np.random.default_rng(3).normal(size=(80, 6))
    Y, V = latent_states(model, ck, X)
    assert Y.shape == (80, 16) and V.shape == (80, 2)
    ref = RnnDecoder(ck)
    assert np.allclose(V, [ref.predict(x) for x in X], atol=1e-5)  # the same pass as live
    ck["kalman"] = fit_kalman(Y, V, tau_s=0.2, dt=0.05)
    torch.save(ck, tmp_path / "rnn_lkf.pt")
    dec, _, bundle = loadDecoder(str(tmp_path / "rnn_lkf.pt"))
    assert isinstance(dec, RnnLatentKalmanDecoder) and bundle["kind"] == "rnn_latent_kalman"
    kf = _KalmanFilter(ck["kalman"])
    assert np.allclose([dec.predict(x) for x in X], [kf.step(y) for y in Y], atol=1e-4)
    dec.setDynamics(tau_s=0.4, processScale=0.5)
    assert dec.dynamics == {"tau_s": 0.4, "processScale": 0.5}
