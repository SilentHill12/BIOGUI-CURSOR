"""Jaw-clench clicks: detector rule, clench decoder, closed-loop clench phase, frozen cursor."""

import itertools

import numpy as np
import pytest

from biogui.modules.center_out.click import ClickDetector
from biogui.modules.center_out.closed_loop import ClosedLoopStateMachine
from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.schedule import TrialSchedule
from biogui.modules.center_out.sources import DecodedSource
from biogui.modules.center_out.state_machine import CLENCH, HOLD_TARGET, MOVE_BACK


def feed(det, ps):
    return [i for i, p in enumerate(ps) if det.update(p)]


# ---------- ClickDetector ----------


def test_one_sustained_clench_gives_one_click_after_the_hold():
    det = ClickDetector(0.8, holdWindows=2)
    ps = [0.1] * 5 + [0.95] * 20 + [0.1] * 5
    assert feed(det, ps) == [5 + 2]  # first window above is 5; two more windows above, then the click
    assert det.clicks == 1


def test_spikes_shorter_than_the_hold_do_not_click():
    det = ClickDetector(0.8, holdWindows=2)
    assert feed(det, [0.1, 0.9, 0.9, 0.1, 0.9, 0.1, 0.9, 0.9, 0.2]) == []


def test_hold_zero_clicks_on_the_first_window_above():
    assert feed(ClickDetector(0.5, holdWindows=0), [0.1, 0.6, 0.7]) == [1]


def test_rearm_needs_enough_windows_below_half_the_threshold():
    det = ClickDetector(0.8, holdWindows=0, rearmWindows=3)
    # after the click: a dip to 0.5 (not below 0.4) and only two windows below 0.4 do not re-arm
    ps = [0.9, 0.5, 0.9, 0.3, 0.3, 0.9, 0.3, 0.3, 0.3, 0.9]
    assert feed(det, ps) == [0, 9]


def test_engaged_from_first_window_above_until_rearmed():
    det = ClickDetector(0.8, holdWindows=1, rearmWindows=2)
    states = []
    for p in [0.1, 0.9, 0.9, 0.9, 0.3, 0.3, 0.1, 0.9, 0.1]:
        det.update(p)
        states.append(det.engaged)
    # engaged at the first window above (before the click), through the clench and re-arm; a lone
    # spike engages only while it lasts
    assert states == [False, True, True, True, True, False, False, True, False]


def test_offline_clicks_use_the_same_rule():
    from analysis.clench_detect import clicks

    ps = np.random.default_rng(0).random(500) ** 0.3
    det = ClickDetector(0.8, holdWindows=2)
    assert list(clicks(ps, 0.8, 2)) == feed(det, ps)


@pytest.mark.parametrize("args", [(0.0, 0), (1.0, 0), (0.5, -1), (0.5, 0, 0)])
def test_bad_settings_are_refused(args):
    with pytest.raises(ValueError):
        ClickDetector(*args)


# ---------- Frozen cursor ----------


def test_frozen_cursor_does_not_move_and_resumes_after():
    src = DecodedSource()
    src.setLive(True)
    src.setVelocity(1.0, 0.0)
    src.position(0.0)
    src.setFrozen(True)
    assert src.position(0.5) == (0.0, 0.0)
    src.setFrozen(False)
    assert src.position(0.7) == pytest.approx((0.2, 0.0))


# ---------- Clench decoder ----------

torch = pytest.importorskip("torch")
from analysis.clench_detect import ClenchCNN  # noqa: E402

from biogui.modules.center_out.decoder import CnnDecoder, loadDecoder  # noqa: E402

N_CH = 5


def clenchCheckpoint(seed=0):
    torch.manual_seed(seed)
    model = ClenchCNN(N_CH).eval()
    return {
        "state_dict": model.state_dict(),
        "cnn_config": model.config,
        "outputs": ["vx", "vy", "clench"],
        "mu": torch.zeros(N_CH), "sd": torch.ones(N_CH),
        "ymu": torch.tensor([0.1, -0.2]), "ysd": torch.tensor([0.5, 2.0]),
        "features": {"drop_channels": [], "channels": list(range(N_CH)), "win_s": 0.2, "step_s": 0.05,
                     "causal": True, "running_level_tau_s": 30.0, "log": True, "start_scale": 0.02, "fs": 1994.0},
        "labels": {"kind": "fake", "lag_ms": 250},
        "clench": {"threshold": 0.8, "hold_ms": 100, "rearm_windows": 3},
        "training": {"session": "fake"},
    }, model


def test_clench_checkpoint_streams_velocity_and_clench_like_one_pass():
    ck, model = clenchCheckpoint()
    X = np.random.default_rng(0).normal(0, 1, (120, N_CH)).astype(np.float32)
    dec = CnnDecoder(ck)
    assert dec.clickSettings == ck["clench"]
    streamed, probs = [], []
    for x in X:
        streamed.append(dec.predict(x))
        probs.append(dec.clench)
    with torch.no_grad():
        out = model(torch.tensor(X).T[None])[0].numpy()
    assert np.allclose(streamed, out[:2].T * ck["ysd"].numpy() + ck["ymu"].numpy(), atol=1e-5)
    assert np.allclose(probs, 1 / (1 + np.exp(-out[2])), atol=1e-5)


def test_decoder_is_warm_after_one_receptive_field():
    ck, _ = clenchCheckpoint()
    dec = CnnDecoder(ck)
    for i in range(dec.receptive):
        assert not dec.warm
        dec.predict(np.zeros(N_CH, np.float32))
    assert dec.warm


def test_clench_checkpoint_loads_from_file(tmp_path):
    ck, _ = clenchCheckpoint()
    path = tmp_path / "clench.pt"
    torch.save(ck, path)
    dec, live, bundle = loadDecoder(str(path))
    assert dec.clickSettings == ck["clench"] and bundle["clench"] == ck["clench"]
    assert live.inputSize == N_CH


def test_velocity_checkpoint_has_no_clench():
    from analysis.decoder_quickstart import CNN

    model = CNN(N_CH)
    ck, _ = clenchCheckpoint()
    ck = {k: v for k, v in ck.items() if k not in ("clench", "outputs")}
    ck.update(state_dict=model.state_dict(), cnn_config=model.config)
    dec = CnnDecoder(ck)
    dec.predict(np.zeros(N_CH, np.float32))
    assert dec.clickSettings is None and dec.clench is None


# ---------- Closed-loop clench phase and config ----------


@pytest.fixture
def clenchConfig(testConfig):
    cfg = dict(testConfig, source="decoded", holdTolerance=0.12, reachTimeout_ms=1000, start_ms=10000, nTrials=2,
               rest_ms=500, decoder={"path": "x.pt", "gain": 1.0, "deadZone": 0.0, "smoothing": 1})
    cfg["phases_ms"] = {"holdCenter": 200, "cue": 100, "moveOut": 1, "holdTarget": 200, "clench": 300,
                        "moveBack": 1, "holdEnd": 200}
    out, err = validateCenterOutConfig(cfg)
    assert out is not None, err
    return out


def run(sm, tEnd=30.0, dt=0.01):
    """A perfect cursor: always where the task wants it."""
    states, t, state = [], 0.0, None
    while t < tEnd:
        cursor = (state.planned_x, state.planned_y) if state is not None else (0.0, 0.0)
        state = sm.update(t, cursor)
        states.append((t, state))
        if state.kind == "done":
            break
        t += dt
    return states


def test_closed_loop_clench_phase_after_a_held_target(clenchConfig):
    sm = ClosedLoopStateMachine(clenchConfig, TrialSchedule(2, 8, 1))
    states = run(sm)
    phases = [k for k, _ in itertools.groupby(s.phase for _, s in states if s.trial == 1)]
    assert phases == [1, 2, 3, HOLD_TARGET, CLENCH, MOVE_BACK, 6]
    clench = next(s for s in sm.segments if s.phase == CLENCH)
    assert clench.duration_ms == pytest.approx(300, abs=20)
    assert clench.trigger == clench.trial * 100 + clench.target * 10 + CLENCH
    for _, s in states:
        if s.phase == CLENCH:
            # cursor frozen by the task, the target stays lit and planned on it
            assert not s.cursorLive and s.targetLit and (s.planned_x, s.planned_y) == (s.target_x, s.target_y)
    assert [r["outcome"] for r in sm.results] == ["hit", "hit"]


def test_no_clench_phase_unless_configured(clenchConfig):
    cfg = dict(clenchConfig, phases_ms={k: v for k, v in clenchConfig["phases_ms"].items() if k != "clench"})
    sm = ClosedLoopStateMachine(cfg, TrialSchedule(2, 8, 1))
    assert CLENCH not in {s.phase for _, s in run(sm)}


@pytest.mark.parametrize("extra,ok", [({"clickThreshold": 0.7, "clickHold_ms": 50}, True),
                                      ({"clickThreshold": 1.5}, False), ({"clickHold_ms": -1}, False),
                                      ({"clickSpeed": 1}, False)])
def test_decoder_click_overrides(clenchConfig, extra, ok):
    cfg = dict(clenchConfig, decoder={**clenchConfig["decoder"], **extra})
    assert (validateCenterOutConfig(cfg)[0] is not None) == ok


# ---------- Fine-tuning a clench model ----------


def clenchSeqs(n, T=300, seed=0):
    """Sequences where channel 0 carries the clench and channel 1 the velocity."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        X = rng.normal(0, 1, (N_CH, T))
        c = (np.sin(np.arange(T) / 15) > 0.8).astype(int)
        X[0] += 3 * c
        Y = np.vstack([X[1], -X[1]]) * 0.3
        out.append((X, Y, np.ones(T, bool), c))
    return out


def test_finetune_clench_shared_standardization_keeps_scale_and_settings_and_learns():
    from analysis.clench_detect import finetuneClenchCnn, sharedStats

    ck, _ = clenchCheckpoint()
    original = {k: v.clone() for k, v in ck["state_dict"].items()}
    train, test = clenchSeqs(3), clenchSeqs(1, seed=5)
    [(v0, p0)], _ = finetuneClenchCnn(ck, train, test, 0, 64, "cpu")
    [(v1, p1)], (model, stats) = finetuneClenchCnn(ck, train, test, 60, 64, "cpu")
    mu, sd = sharedStats(train)
    assert np.allclose(stats["mu"], mu[:, 0]) and np.ptp(stats["mu"]) == 0 and np.ptp(stats["sd"]) == 0  # one for all
    assert np.allclose(stats["ymu"], [0.1, -0.2]) and np.allclose(stats["ysd"], [0.5, 2.0])
    c = test[0][3]
    bce = lambda p: -np.mean(c * np.log(p + 1e-9) + (1 - c) * np.log(1 - p + 1e-9))
    assert bce(p1) < 0.5 * bce(p0)  # the clench output learned
    assert np.mean((v1 - test[0][1].T) ** 2) < np.mean((v0 - test[0][1].T) ** 2)  # and velocity
    assert all(torch.equal(v, original[k]) for k, v in ck["state_dict"].items())  # checkpoint untouched


def test_panel_shows_click_check_lines(qapp, monkeypatch):
    from biogui.modules.center_out import CenterOutController

    module = CenterOutController(fullScreen=False)
    monkeypatch.setattr(module.configWidget, "loadConfig", lambda p: True)
    module._finetuneSettings = {"subject": "subject2", "from": "models/c.pt", "closedLoopConfig": "configs/cl.json"}
    module._finetuneLines = ["  fine-tuned         80%     70%           90%",
                             "clicks, same models (threshold 0.8, hold 100 ms): clenches clicked, false clicks per minute",
                             "  clicks as is              10/16   1.20/min",
                             "  clicks fine-tuned         15/16   0.30/min", "saved models/c_ft_x.pt (fine-tuned 150 epochs)"]
    module._onFinetuneFinished(0, __import__("PySide6.QtCore", fromlist=["QProcess"]).QProcess.NormalExit)
    status = module.configWidget.statusLabel.text()
    assert "Clicks (clenches clicked, false/min): as is 10/16 1.20/min; fine-tuned 15/16 0.30/min" in status


def test_summarize_clicks_counts_hits_misses_and_false():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from summarize_clicks import summarize

    seg = lambda kind, start, dur, phase=0, trial=0: {"kind": kind, "planned_start_perf": 100 + start,
                                                      "duration_ms": dur * 1000, "phase": phase, "trial": trial}
    click = lambda t, phase, segment="trial": {"t_task_s": t, "phase": phase, "segment": segment}
    session = {"taskStart": {"perf": 100.0}, "click": {"threshold": 0.8},
               "segments": [seg("start", 0, 10), seg("trial", 10, 2, 3, 1), seg("trial", 12, 1.5, 7, 1),
                            seg("trial", 13.5, 2, 5, 1), seg("rest", 15.5, 2), seg("trial", 17.5, 1.5, 7, 2),
                            seg("trial", 19, 41, 5, 2)],
               # a hit 300 ms into trial 1's clench, a double click, a click during the move out, a rest click;
               # trial 2's clench is missed
               "clicks": [click(12.3, 7), click(12.9, 7), click(11.0, 3), click(16.0, 0, "rest")]}
    s = summarize(session)
    assert (s["clench_phases"], s["hits"], s["missed"], s["false"]) == (2, 1, 1, 3)
    assert s["latency_ms_median"] == pytest.approx(300)
    assert s["false_where"] == {"clench": 1, "move out": 1, "rest": 1}
    assert s["task_minutes"] == pytest.approx(50 / 60)  # START screen excluded
