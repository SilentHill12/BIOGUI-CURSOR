"""The closed-loop framework: live features, decoder files, cursor, task logic, module."""

import csv
import json
import math
import time

import numpy as np
import pytest

from biogui.modules.center_out.closed_loop import ClosedLoopStateMachine
from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.decoder import LinearDecoder, loadDecoder
from biogui.modules.center_out.live_features import DEFAULT_SPEC, LiveFeatures
from biogui.modules.center_out.schedule import TrialSchedule
from biogui.modules.center_out.sources import DecodedSource
from biogui.modules.center_out.state_machine import REST_TRIGGER

FS = 2000.0
P_US = 2500.0
SPEC = {"fs": FS}


def fake_stream(nBlocks, nCh=4, seed=0):
    """Noise-like EMG on a DC offset, and headset timestamps for each block of 5 samples."""
    rng = np.random.default_rng(seed)
    emg = rng.normal(0, 1, (nBlocks * 5, nCh)) * (1 + np.arange(nCh)) + 100 * np.arange(nCh)
    ts = 1e15 + np.arange(nBlocks) * P_US
    return emg, ts


def feed(live, emg, ts, blocksPerPacket, calibrateAfterWindows=30):
    """Feed in packets; returns all windows. Calibration is asked for after the first packets."""
    out = []
    for i in range(0, len(ts), blocksPerPacket):
        out += live.process(emg[i * 5 : (i + blocksPerPacket) * 5], ts[i : i + blocksPerPacket])
        if sum(w.x is None for w in out) >= calibrateAfterWindows:
            live.finishCalibration()
    return out


# ---------- Live features ----------


def test_first_packet_is_skipped():
    emg, ts = fake_stream(80)
    live = LiveFeatures([0, 1], SPEC)
    assert live.process(emg[:200], ts[:40]) == []
    assert live.stats["skipped_first"] == 1
    assert live.process(emg[200:400], ts[40:80]) != [] or live._total == 200


def test_windows_do_not_depend_on_packet_size():
    emg, ts = fake_stream(4000)
    # The same first packet (it is skipped), then different packet sizes
    a, b = LiveFeatures([0, 1, 2], SPEC), LiveFeatures([0, 1, 2], SPEC)
    a.process(emg[:200], ts[:40])
    b.process(emg[:200], ts[:40])
    wa = feed(a, emg[200:], ts[40:], 40, 10**9)
    wb = feed(b, emg[200:], ts[40:], 7, 10**9)
    assert len(wa) == len(wb) > 100
    assert all(x.device_ts_us == y.device_ts_us for x, y in zip(wa, wb))
    assert np.allclose([w.rms for w in wa], [w.rms for w in wb], rtol=1e-9)


def test_causal_later_data_does_not_change_earlier_windows():
    emg, ts = fake_stream(2000)
    a, b = LiveFeatures([0, 1], SPEC), LiveFeatures([0, 1], SPEC)
    wa = feed(a, emg, ts, 40)
    wb = feed(b, emg[:5000], ts[:1000], 40)
    assert np.array_equal(np.array([w.rms for w in wa[: len(wb)]]), np.array([w.rms for w in wb]))


def test_no_output_until_calibrated_and_relative_amplitude_is_kept():
    emg, ts = fake_stream(4000)
    live = LiveFeatures([0, 1, 2, 3], SPEC)
    windows = feed(live, emg, ts, 40)
    assert windows[0].x is None and live.calibrated
    late = np.array([w.x for w in windows if w.x is not None])
    # Channels have amplitudes 1:2:3:4, and nothing normalizes them separately
    means = late.mean(0)
    assert means / means[0] == pytest.approx([1, 2, 3, 4], rel=0.05)


def test_channel_ratios_remove_overall_loudness():
    emg, ts = fake_stream(4000)
    spec = {**SPEC, "log_inputs": True}
    plain, ratio = LiveFeatures([0, 1, 2, 3], spec), LiveFeatures([0, 1, 2, 3], {**spec, "ratios": True})
    xp = np.array([w.x for w in feed(plain, emg, ts, 40) if w.x is not None])
    xr = np.array([w.x for w in feed(ratio, emg, ts, 40) if w.x is not None])
    # Each window is the log envelopes minus their mean over channels
    assert np.allclose(xr, xp - xp.mean(1, keepdims=True))
    assert np.allclose(xr.mean(1), 0)
    # Making every channel twice as loud changes nothing (after the level settles)
    loud = LiveFeatures([0, 1, 2, 3], {**spec, "ratios": True})
    x2 = np.array([w.x for w in feed(loud, 2 * (emg - emg.mean(0)) + emg.mean(0), ts, 40) if w.x is not None])
    assert np.allclose(x2, xr, atol=1e-6)


def test_ratios_need_log_inputs():
    with pytest.raises(ValueError):
        LiveFeatures([0, 1], {**SPEC, "ratios": True})


def test_lowpass_adds_a_section():
    assert LiveFeatures([0], SPEC)._sos.shape[0] + 2 == LiveFeatures([0], {**SPEC, "lowpass_hz": 500.0})._sos.shape[0]


def test_history_stacks_previous_windows():
    emg, ts = fake_stream(2000)
    live = LiveFeatures([0, 1], {**SPEC, "history": 2})
    assert live.inputSize == 6
    x = [w.x for w in feed(live, emg, ts, 40) if w.x is not None]
    assert x[5].shape == (6,)
    assert np.array_equal(x[5][2:4], x[4][:2]) and np.array_equal(x[5][4:6], x[3][:2])


def test_dropouts_are_filled_and_keep_the_time_base():
    emg, ts = fake_stream(1000)
    keep = np.r_[0:300, 318:1000]  # 18 blocks dropped
    e = emg.reshape(1000, 5, -1)[keep].reshape(-1, emg.shape[1])
    full, cut = LiveFeatures([0, 1], SPEC), LiveFeatures([0, 1], SPEC)
    wf = feed(full, emg, ts, 40, 10**9)
    wc = feed(cut, e, ts[keep], 40, 10**9)
    assert cut.stats["gaps"] == 1 and cut.stats["filled_samples"] == 90
    # Windows far from the gap line up in headset time with the uninterrupted stream
    tf = {round(w.device_ts_us): w.rms for w in wf}
    later = [w for w in wc if w.device_ts_us > ts[500]]
    assert later and all(abs(w.device_ts_us - min(tf, key=lambda k: abs(k - w.device_ts_us))) < 1500 for w in later[:5])


def test_corrupt_samples_after_a_dropout_are_replaced():
    emg, ts = fake_stream(200)
    keep = np.r_[0:100, 118:200]
    e = emg.reshape(200, 5, -1)[keep].reshape(-1, emg.shape[1])
    e[500:503] += 5000  # the first samples after the dropout
    live = LiveFeatures([0, 1], SPEC)
    live.process(e[:5], ts[keep][:1])
    live.process(e[5:], ts[keep][1:])
    assert live.stats["corrupt_replaced"] == 3


def test_unknown_feature_setting_is_refused():
    with pytest.raises(ValueError):
        LiveFeatures([0], {"window": 3})


# ---------- Decoder files ----------


def write_decoder(path, channels=(0, 1), coef=None, **over):
    n = len(channels)
    coef = coef if coef is not None else np.zeros((2, n)).tolist()
    bundle = {"kind": "linear", "channels": list(channels), "features": SPEC, "coef": coef, "intercept": [0.0, 0.0]}
    bundle.update(over)
    path.write_text(json.dumps(bundle))
    return str(path)


def test_load_decoder_and_predict(tmp_path):
    decoder, live, bundle = loadDecoder(write_decoder(tmp_path / "d.json", coef=[[1, 0], [0, 2]], intercept=[0.5, 0]))
    assert isinstance(decoder, LinearDecoder) and live.channels == [0, 1]
    assert decoder.predict(np.array([1.0, 1.0])) == (1.5, 2.0)


@pytest.mark.parametrize("over", [{"kind": "nope"}, {"coef": [[1, 2, 3], [1, 2, 3]]}, {"coef": [1, 2]},
                                  {"features": {"bad": 1}}])
def test_bad_decoder_files_are_refused(tmp_path, over):
    with pytest.raises(ValueError):
        loadDecoder(write_decoder(tmp_path / "d.json", **over))


def test_missing_decoder_file_is_refused(tmp_path):
    with pytest.raises(ValueError):
        loadDecoder(str(tmp_path / "none.json"))


# ---------- Cursor ----------


def test_cursor_integrates_velocity_between_updates():
    s = DecodedSource(gain=2.0)
    s.setLive(True)
    s.position(0.0)
    s.setVelocity(0.1, -0.2)
    assert s.position(1.0) == pytest.approx((0.2, -0.4))
    assert s.position(1.0) == pytest.approx((0.2, -0.4))  # same time, no extra movement


def test_dead_zone_and_no_jump_at_its_edge():
    s = DecodedSource(deadZone=0.5)
    s.setLive(True)
    s.position(0.0)
    s.setVelocity(0.4, 0.0)
    assert s.position(1.0) == (0.0, 0.0)
    s.setVelocity(0.5001, 0.0)
    assert s.position(2.0)[0] == pytest.approx(0.0001, abs=1e-6)
    s.setVelocity(1.0, 0.0)
    assert s.position(3.0)[0] == pytest.approx(0.5001, abs=1e-6)


def test_smoothing_is_a_moving_average_of_past_outputs():
    s = DecodedSource(smoothing=2)
    s.setLive(True)
    s.position(0.0)
    s.setVelocity(1.0, 0.0)
    assert s.position(1.0)[0] == pytest.approx(1.0)
    s.setVelocity(0.0, 0.0)
    assert s.position(1.5)[0] == pytest.approx(1.0)  # clamped at the edge; average is 0.5
    s.recenter()
    s.setVelocity(0.0, 1.0)
    assert s.position(2.0)[1] == pytest.approx(0.5)  # recentre also forgets the past


def test_cursor_stays_in_the_workspace_and_only_moves_while_live():
    s = DecodedSource()
    s.position(0.0)
    s.setVelocity(5.0, -5.0)
    assert s.position(1.0) == (0.0, 0.0)  # not live
    s.setLive(True)
    assert s.position(2.0) == (1.0, -1.0)


# ---------- Task logic ----------


@pytest.fixture
def clConfig(testConfig):
    cfg = dict(testConfig, source="decoded", holdTolerance=0.12, reachTimeout_ms=1000, start_ms=10000, nTrials=2,
               rest_ms=500, decoder={"path": "x.json", "gain": 1.0, "deadZone": 0.0, "smoothing": 1})
    cfg["phases_ms"] = {"holdCenter": 200, "cue": 100, "moveOut": 1, "holdTarget": 200, "moveBack": 1, "holdEnd": 200}
    out, err = validateCenterOutConfig(cfg)
    assert out is not None, err
    return out


def run(sm, cursorFor, tEnd=30.0, dt=0.01):
    """Step the task; cursorFor(state of last frame) gives the cursor. Returns states."""
    states, t, state = [], 0.0, None
    while t < tEnd:
        state = sm.update(t, cursorFor(state))
        states.append((t, state))
        if state.kind == "done":
            break
        t += dt
    return states


def perfect(state):
    """Jumps to wherever the task wants the cursor."""
    return (state.planned_x, state.planned_y) if state is not None else (0.0, 0.0)


def test_perfect_cursor_hits_every_trial(clConfig):
    sm = ClosedLoopStateMachine(clConfig, TrialSchedule(2, 8, 1))
    states = run(sm, perfect)
    assert states[-1][1].kind == "done" and states[-1][1].hits == 2 and states[-1][1].returns == 2
    assert [r["outcome"] for r in sm.results] == ["hit", "hit"]
    assert all(r["target_hit"] and r["returned"] for r in sm.results)
    assert all(r["reach_ms"] < 50 and r["return_ms"] < 50 for r in sm.results)
    phases = [s.phase for _, s in states if s.trial == 1]
    assert sorted(set(phases)) == [1, 2, 3, 4, 5, 6]
    # Phases come in order, triggers follow the open-loop code, rest is -999
    assert [k for k, _ in __import__("itertools").groupby(phases)] == [1, 2, 3, 4, 5, 6]
    for _, s in states:
        if s.kind == "trial":
            assert s.trigger == s.trial * 100 + s.target * 10 + s.phase
    assert {s.trigger for _, s in states if s.kind == "rest"} == {REST_TRIGGER}


def test_cursor_that_never_moves_times_out(clConfig):
    sm = ClosedLoopStateMachine(clConfig, TrialSchedule(2, 8, 1))
    states = run(sm, lambda st: (0.0, 0.0))
    assert [r["outcome"] for r in sm.results] == ["timeout_reach"] * 2
    assert states[-1][1].hits == 0 and states[-1][1].returns == 0
    assert not any(r["target_hit"] or r["returned"] for r in sm.results)
    in3 = [t for t, s in states if s.trial == 1 and s.phase == 3]
    assert in3[-1] - in3[0] == pytest.approx(1.0, abs=0.03)
    assert not any(s.phase in (4, 5, 6) for _, s in states)


def test_reach_but_no_return_times_out_on_the_way_back(clConfig):
    sm = ClosedLoopStateMachine(clConfig, TrialSchedule(2, 8, 1))
    last = {"p": (0.0, 0.0)}

    def stays(state):
        if state is not None and state.target_x is not None and state.phase >= 3:
            last["p"] = (state.target_x, state.target_y)
        elif state is None or state.kind != "trial":
            last["p"] = (0.0, 0.0)
        return last["p"]

    states = run(sm, stays)
    assert [r["outcome"] for r in sm.results] == ["timeout_return"] * 2
    # The target counts as hit; the return does not
    assert states[-1][1].hits == 2 and states[-1][1].returns == 0
    assert all(r["target_hit"] and not r["returned"] and r["return_ms"] is None for r in sm.results)


def test_leaving_the_target_during_the_hold_restarts_it(clConfig):
    sm = ClosedLoopStateMachine(clConfig, TrialSchedule(2, 8, 1))
    count = {"n": 0}

    def wobble(state):
        if state is not None and state.phase == 4:
            count["n"] += 1
            if count["n"] == 5:  # leaves once, partway through the first hold
                return (0.0, 0.0)
        return perfect(state)

    states = run(sm, wobble)
    phases = [s.phase for _, s in states if s.trial == 1]
    assert [k for k, _ in __import__("itertools").groupby(phases)] == [1, 2, 3, 4, 3, 4, 5, 6]
    assert sm.results[0]["outcome"] == "hit"


def test_cursor_is_frozen_outside_movement_phases_and_recentred(clConfig):
    sm = ClosedLoopStateMachine(clConfig, TrialSchedule(2, 8, 1))
    states = run(sm, perfect)
    for _, s in states:
        assert s.cursorLive == (s.kind == "trial" and s.phase >= 3)
    assert sum(s.recenter for _, s in states) == 2 + 2  # each trial's start and end
    assert [s.segment.index for _, s in states if s.segment is not None] == sorted(
        s.segment.index for _, s in states if s.segment is not None)


def test_segment_durations_are_the_real_ones(clConfig):
    sm = ClosedLoopStateMachine(clConfig, TrialSchedule(2, 8, 1))
    run(sm, perfect)
    for a, b in zip(sm.segments, sm.segments[1:]):
        assert a.end_ms == b.start_ms
    assert sm.segments[0].kind == "start" and sm.segments[0].duration_ms == pytest.approx(10000, abs=20)


@pytest.mark.parametrize("over", [{"holdTolerance": None}, {"holdTolerance": 2}, {"reachTimeout_ms": None},
                                  {"start_ms": 1000}, {"decoder": None}, {"decoder": {"path": "x"}},
                                  {"decoder": {"path": "x", "gain": 0, "deadZone": 0, "smoothing": 1}},
                                  {"decoder": {"path": "x", "gain": 1, "deadZone": -1, "smoothing": 1}},
                                  {"decoder": {"path": "x", "gain": 1, "deadZone": 0, "smoothing": 0}}])
def test_closed_loop_config_validation(clConfig, over):
    assert validateCenterOutConfig(dict(clConfig, **over))[0] is None


def test_open_loop_config_refuses_closed_loop_keys(testConfig):
    assert validateCenterOutConfig(dict(testConfig, decoder={"path": "x"}))[0] is None
    assert validateCenterOutConfig(dict(testConfig, reachTimeout_ms=1000))[0] is None


# ---------- The module, in a Qt event loop ----------


def test_module_end_to_end_with_fake_emg(qapp, clConfig, tmp_path):
    """Real controller, fake BIOGUI: EMG packets in, cursor moving, trials ending, files written."""
    from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from biogui.modules.center_out import CenterOutController
    from biogui.utils import SigData

    class FakeStreaming(QObject):
        rawSignalsReady = Signal(list)
        sigInfo = {"emg": {}, "ts": {}}

        def __init__(self, filePath):
            super().__init__()
            self.filePath = filePath
            self.calls = []

        def setTrigger(self, value):
            self.calls.append(value)

    class FakeMain(QObject):
        streamingStarted = Signal()
        streamingStopped = Signal()
        appClosed = Signal()
        streamingControllersChanged = Signal()

        def __init__(self, ctrls):
            super().__init__()
            self.streamingControllers = ctrls

    class Win(QWidget):
        def __init__(self):
            super().__init__()
            self.moduleContainer = QWidget(self)
            QVBoxLayout(self.moduleContainer)

    # A decoder whose velocity is constant, so the cursor drifts right whatever the EMG is
    decoderPath = write_decoder(tmp_path / "d.json", coef=[[0, 0], [0, 0]], intercept=[0.5, 0.0])
    cfg = dict(clConfig, start_ms=10000, nTrials=1)
    cfgPath = tmp_path / "cfg.json"
    cfg["decoder"] = dict(cfg["decoder"], path=decoderPath)
    cfgPath.write_text(json.dumps(cfg))

    ctrl = FakeStreaming(str(tmp_path / "rec" / "s"))
    main, win = FakeMain({"gapwatch": ctrl}), Win()
    module = CenterOutController(fullScreen=False, fallbackDir=str(tmp_path))
    module.subscribe(main, win)
    assert module.configWidget.loadConfig(str(cfgPath))
    module.configWidget.setEnabledChecked(True)

    emg, ts = fake_stream(12000)
    i = {"n": 0}

    def send():
        n = i["n"]
        if (n + 1) * 40 <= len(ts):
            data = [SigData("emg", emg[n * 200 : (n + 1) * 200], time.time()),
                    SigData("ts", ts[n * 40 : (n + 1) * 40].reshape(-1, 1), time.time())]
            ctrl.rawSignalsReady.emit(data)
            i["n"] += 1

    main.streamingStarted.emit()
    pump = QTimer()
    pump.timeout.connect(send)
    pump.start(100)
    loop = QEventLoop()

    def poll():
        if not module.running:
            loop.quit()

    watch = QTimer()
    watch.timeout.connect(poll)
    watch.start(100)
    QTimer.singleShot(20000, loop.quit)
    loop.exec()
    pump.stop()
    watch.stop()
    assert not module.running
    main.streamingStopped.emit()

    logger = module.logger
    session = json.loads(open(logger.jsonPath, encoding="utf-8").read())
    assert session["status"] == "finished"
    assert session["decoder"]["kind"] == "linear"
    assert len(session["trials"]) == 1
    with open(logger.decoderPath, newline="", encoding="utf-8") as f:
        dec = list(csv.DictReader(f))
    assert len(dec) > 20
    assert float(dec[0]["decoded_vx"]) == pytest.approx(0.5)
    with open(logger.csvPath, newline="", encoding="utf-8") as f:
        frames = list(csv.DictReader(f))
    assert {r["source"] for r in frames} == {"decoded"}
    assert frames[-1]["outcome"] in ("timeout_reach", "timeout_return", "hit")
    moving = [float(r["cursor_x"]) for r in frames if r["phase"] == "3"]
    assert moving[-1] > moving[0]  # the decoder moved the cursor
    trial = [r for r in frames if r["segment"] == "trial" and r["phase"] in ("1", "2")]
    assert all(float(r["cursor_x"]) == 0 for r in trial)  # frozen at the centre before the reach
    assert ctrl.calls[-1] == 0
    assert math.isfinite(float(dec[-1]["process_ms"]))
    assert module._emgController is None and module._liveFeatures is None  # let go of the stream at the end


def test_level_input_appends_the_mean_log_level():
    emg, ts = fake_stream(4000)
    spec = {**SPEC, "log_inputs": True}
    plain = LiveFeatures([0, 1, 2, 3], spec)
    both = LiveFeatures([0, 1, 2, 3], {**spec, "ratios": True, "level_input": True})
    assert both.inputSize == 5
    xp = np.array([w.x for w in feed(plain, emg, ts, 40) if w.x is not None])
    xb = np.array([w.x for w in feed(both, emg, ts, 40) if w.x is not None])
    m = xp.mean(1, keepdims=True)
    # Ratios first, then the level they removed: together they hold the same information as the plain logs
    assert np.allclose(xb, np.hstack([xp - m, m]))


def test_level_input_needs_ratios():
    with pytest.raises(ValueError):
        LiveFeatures([0, 1], {**SPEC, "log_inputs": True, "level_input": True})
