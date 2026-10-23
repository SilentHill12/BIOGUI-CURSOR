"""
Dry runs without hardware: the trigger sequence a full session sends to BIOGUI's
streaming controllers, and the sidecar files it writes.
"""

import csv
import json
import random

import pytest

from biogui.modules.center_out.runner import TaskRunner
from biogui.modules.center_out.schedule import TrialSchedule
from biogui.modules.center_out.session_log import SessionLogger, sidecarPaths
from biogui.modules.center_out.sources import ScriptedSource
from biogui.modules.center_out.state_machine import TaskStateMachine


class FakeStreamingController:
    """Records setTrigger calls with the (fake) time they were made."""

    def __init__(self, clock, filePath=None):
        self.calls = []
        self.trigger = None
        self.filePath = filePath
        self._clock = clock

    def setTrigger(self, value):
        self.trigger = value
        self.calls.append((self._clock(), value))


class FakeClock:
    def __init__(self, t0=1000.0):
        self.t = t0

    def __call__(self):
        return self.t


def expectedTriggers(targets):
    seq = [0]
    for i, k in enumerate(targets):
        trial = i + 1
        seq += [trial * 100 + k * 10 + p for p in range(1, 7)]
        if trial < len(targets):
            seq.append(-999)
    return seq + [0]


def test_full_session_triggers_and_logs(config, tmp_path):
    clock = FakeClock()
    wall = lambda: 1.7e9 + clock.t  # noqa: E731
    ctrls = [FakeStreamingController(clock), FakeStreamingController(clock)]

    schedule = TrialSchedule(config["nTrials"], config["nTargets"], config["seed"])
    sm = TaskStateMachine(config, schedule)
    csvPath, jsonPath = sidecarPaths(str(tmp_path / "subj"), str(tmp_path), "stamp")
    logger = SessionLogger(csvPath, jsonPath, config, schedule, sm)

    def setTrigger(v):
        for c in ctrls:
            c.setTrigger(v)

    runner = TaskRunner(sm, ScriptedSource(sm), setTrigger, logger, clock, wall)
    runner.start()
    perf0 = clock.t

    # 60 Hz frames with jitter, plus a few long stalls
    rng = random.Random(0)
    nFrames = 0
    while not runner.done:
        runner.tick()
        nFrames += 1
        clock.t += 1 / 60 + rng.uniform(-0.002, 0.004) + (0.08 if rng.random() < 0.002 else 0)
    runner.stop("completed")

    # 1. Trigger sequence matches the schedule, identical on every controller
    values = [v for _, v in ctrls[0].calls]
    assert values == expectedTriggers(schedule.targets)
    assert ctrls[0].calls == ctrls[1].calls
    assert len(values) == 1 + 64 * 7 - 1 + 1
    assert values.count(-999) == 63

    # 2. Every trigger set within one frame (plus stall) of its planned start
    lags = []
    for seg, (tSet, v) in zip(sm.segments, ctrls[0].calls):
        assert v == seg.trigger
        lag = tSet - (perf0 + seg.start_ms / 1000)
        assert 0 <= lag < 0.1
        lags.append(lag)
    assert sorted(lags)[len(lags) // 2] < 1 / 60 + 0.004

    # 3. Frame log: one row per frame, rest rows show -999, cursor == planned
    with open(csvPath, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == nFrames - 1  # the final "done" tick is not logged
    assert {r["trigger"] for r in rows if r["segment"] == "rest"} == {"-999"}
    assert {r["trigger"] for r in rows if r["segment"] == "start"} == {"0"}
    for r in rows:
        assert r["cursor_x"] == r["planned_x"] and r["cursor_y"] == r["planned_y"]
        assert r["source"] == "scripted"
        if r["segment"] == "trial":
            trial, target, phase = int(r["trial"]), int(r["target"]), int(r["phase"])
            assert int(r["trigger"]) == trial * 100 + target * 10 + phase
            assert target == schedule.targets[trial - 1]

    # 4. Session file: seed, order, every segment observed
    with open(jsonPath) as f:
        session = json.load(f)
    assert session["status"] == "finished"
    assert session["seed"] == config["seed"]
    assert session["targetOrder"] == schedule.targets
    assert len(session["segments"]) == len(sm.segments)
    for seg in session["segments"]:
        assert seg["observed_start_perf"] is not None
        assert 0 <= seg["observed_start_perf"] - seg["planned_start_perf"] < 0.1
        assert seg["observed_start_wall_ms"] - seg["observed_start_perf"] * 1000 == pytest.approx(1.7e12)


def test_controller_in_qt_event_loop(qapp, testConfig, tmp_path):
    """The real module, driven by fake BIOGUI signals, with real timers."""
    import time

    from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from biogui.modules.center_out import CenterOutController

    class FakeMainController(QObject):
        streamingStarted = Signal()
        streamingStopped = Signal()
        appClosed = Signal()
        streamingControllersChanged = Signal()

        def __init__(self, ctrls):
            super().__init__()
            self.streamingControllers = ctrls

    class FakeMainWin(QWidget):
        def __init__(self):
            super().__init__()
            self.moduleContainer = QWidget(self)
            QVBoxLayout(self.moduleContainer)

    configPath = tmp_path / "cfg.json"
    configPath.write_text(json.dumps(testConfig))
    ctrl = FakeStreamingController(time.perf_counter, filePath=str(tmp_path / "rec" / "subj01"))
    main, win = FakeMainController({"gapwatch": ctrl}), FakeMainWin()

    module = CenterOutController(fullScreen=False, fallbackDir=str(tmp_path / "fallback"))
    module.subscribe(main, win)
    assert module.configWidget.loadConfig(str(configPath))
    module.configWidget.groupBox.setChecked(True)
    module.configWidget._checkHandler(True)
    assert ctrl.calls[-1][1] == 0  # armed before streaming starts

    main.streamingStarted.emit()
    sm = TaskStateMachine(testConfig, TrialSchedule(8, 8, testConfig["seed"]))
    loop = QEventLoop()
    QTimer.singleShot(int(sm.duration_ms + 500), loop.quit)
    loop.exec()
    main.streamingStopped.emit()

    values = [v for _, v in ctrl.calls]
    # armed 0, START 0, trials and rests, 0 at the end, 0 after stop
    assert values[2:-2] == expectedTriggers(TrialSchedule(8, 8, testConfig["seed"]).targets)[1:-1]
    assert values[-2:] == [0, 0]

    logger = module.logger
    assert logger.csvPath.startswith(str(tmp_path / "rec" / "subj01_cursor_log_"))
    with open(logger.jsonPath) as f:
        session = json.load(f)
    assert session["status"] == "finished"
    assert session["recordings"] == {"gapwatch": str(tmp_path / "rec" / "subj01")}
    assert session["frameIntervals"]["nFrames"] > 100
