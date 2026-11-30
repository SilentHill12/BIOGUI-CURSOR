"""System mouse (free cursor drives the Windows pointer): config, velocity to pixels, safety, module."""

import json
import time

import pytest

from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.system_mouse import (
    MAX_STEP_S, SYSTEM_MOUSE_DEFAULTS, VK_ESCAPE, SystemMouse, clampToBounds, velocityToPixels,
)

FREE = {"task": "free_cursor", "duration_s": 60, "cursorSize": 0.06, "start_ms": 10000, "source": "decoded",
        "decoder": {"path": "x.json", "gain": 1.0, "deadZone": 0.0, "smoothing": 1}}


class FakeBackend:
    """Win32Mouse stand-in: a pointer on a 1920 x 1080 desktop, no OS calls."""

    def __init__(self, pos=(960, 540), bounds=(0, 0, 1920, 1080), ownWindowPid=None):
        self.pos = pos
        self.bounds = bounds
        self.sets, self.leftClicks = [], 0
        self.keys = set()
        self.windowPid = ownWindowPid

    def cursorPos(self):
        return self.pos

    def setCursorPos(self, x, y):
        self.sets.append((x, y))
        left, top, right, bottom = self.bounds
        self.pos = (min(max(x, left), right - 1), min(max(y, top), bottom - 1))

    def leftClick(self):
        self.leftClicks += 1

    def screenBounds(self):
        return self.bounds

    def keyDown(self, vk):
        return vk in self.keys

    def windowProcessAt(self, x, y):
        return self.windowPid


def make(settings=None, **backend):
    events = []
    b = FakeBackend(**backend)
    m = SystemMouse({**SYSTEM_MOUSE_DEFAULTS, "enabled": True, **(settings or {})}, b,
                    onEvent=lambda e, f: events.append((e, f)), ownPid=1234)
    return m, b, events


# ---------- config ----------


def test_free_cursor_without_system_mouse_is_valid():
    out, err = validateCenterOutConfig(dict(FREE))
    assert out is not None, err
    assert out["systemMouse"] is None


def test_system_mouse_defaults_filled_in():
    out, err = validateCenterOutConfig(dict(FREE, systemMouse={"enabled": True}))
    assert out is not None, err
    assert out["systemMouse"] == {**SYSTEM_MOUSE_DEFAULTS, "enabled": True}
    assert out["systemMouse"]["clicks"] is False  # clicks off unless asked for


def test_system_mouse_full_block():
    block = {"enabled": True, "clicks": True, "speed_px_s": 1200, "takeover_px": 25, "taskWindow": "normal"}
    out, err = validateCenterOutConfig(dict(FREE, systemMouse=block))
    assert out is not None, err
    assert {k: out["systemMouse"][k] for k in block} == block  # (plus the pointer-assist defaults)


@pytest.mark.parametrize("block", [
    True, [], {"enabled": "yes"}, {"clicks": 1}, {"speed_px_s": 0}, {"speed_px_s": -5}, {"speed_px_s": "fast"},
    {"speed_px_s": 1e6}, {"takeover_px": 0}, {"takeover_px": 2.5}, {"taskWindow": "hidden"}, {"hotkey": "F8"},
])
def test_system_mouse_bad_blocks_refused(block):
    out, err = validateCenterOutConfig(dict(FREE, systemMouse=block))
    assert out is None and "systemMouse" in err


def test_system_mouse_only_for_free_cursor(testConfig):
    assert validateCenterOutConfig(dict(testConfig, systemMouse={"enabled": True}))[0] is None


# ---------- velocity to pixels ----------


def test_velocity_to_pixels_scales_and_flips_y():
    assert velocityToPixels(1.0, 0.0, 0.01, 800) == pytest.approx((8.0, 0.0))
    assert velocityToPixels(0.0, 1.0, 0.01, 800) == pytest.approx((0.0, -8.0))  # y up on the task, down on screen
    assert velocityToPixels(-0.5, -0.25, 0.02, 1000) == pytest.approx((-10.0, 5.0))


def test_velocity_to_pixels_caps_long_gaps_and_ignores_negative_dt():
    assert velocityToPixels(1.0, 0.0, 5.0, 800) == pytest.approx((800 * MAX_STEP_S, 0.0))
    assert velocityToPixels(1.0, 1.0, -0.1, 800) == (0.0, -0.0)


def test_clamp_to_bounds():
    b = (-1920, 0, 1920, 1080)  # a second screen on the left
    assert clampToBounds(-5000, 500, b) == (-1920, 500)
    assert clampToBounds(5000, -10, b) == (1919, 0)
    assert clampToBounds(10.5, 1079.9, b) == (10.5, 1079)


# ---------- driver ----------


def test_no_motion_before_the_free_segment():
    m, b, events = make()
    assert m.move(1.0, 0.0, 0.0) is None and m.move(1.0, 0.0, 0.5) is None  # START screen: hands off
    assert b.sets == [] and events == []


def test_moves_from_where_the_pointer_was():
    m, b, events = make(pos=(100, 200))
    m.setLive(True)
    assert events == [("engage", {"reason": "segment live", "x": 100, "y": 200, "admin": False})]
    m.move(1.0, 0.5, 10.0)  # first call: time zero, no move
    assert b.sets == []
    for i in range(1, 11):  # 10 frames of 10 ms at (1, 0.5) units / s, 800 px / s per unit
        m.move(1.0, 0.5, 10.0 + 0.01 * i)
    assert b.pos == (180, 160)


def test_sub_pixel_motion_accumulates():
    m, b, _ = make(pos=(0, 0))
    m.setLive(True)
    m.move(0.05, 0.0, 0.0)
    for i in range(1, 101):  # 0.05 units / s * 800 px = 40 px / s: 0.4 px per frame
        m.move(0.05, 0.0, 0.01 * i)
    assert b.pos == (40, 0)


def test_clamped_to_the_desktop():
    m, b, _ = make(pos=(1910, 5))
    m.setLive(True)
    m.move(10.0, 10.0, 0.0)
    for i in range(1, 20):
        m.move(10.0, 10.0, 0.05 * i)
    assert b.pos == (1919, 0)
    assert all(0 <= x < 1920 and 0 <= y < 1080 for x, y in b.sets)


def test_frozen_holds_still():
    m, b, _ = make()
    m.setLive(True)
    m.move(1.0, 0.0, 0.0)
    m.move(1.0, 0.0, 0.1, frozen=True)
    assert b.sets == []


def test_escape_anywhere_disengages_until_m():
    m, b, events = make()
    m.setLive(True)
    b.keys.add(VK_ESCAPE)
    assert m.pollEscape() and not m.engaged
    assert events[-1] == ("disengage", {"reason": "Escape"})
    assert not m.pollEscape()  # still held: one press, one event
    b.keys.clear()
    m.setLive(False)
    m.setLive(True)  # a new live segment does not take it back
    assert not m.engaged
    m.move(1.0, 0.0, 0.0)
    m.move(1.0, 0.0, 0.1)
    assert b.sets == []
    m.toggle()  # M in the task window
    assert m.engaged and events[-1][0] == "engage"


def test_hand_on_the_mouse_disengages():
    m, b, events = make(pos=(500, 500))
    m.setLive(True)
    m.move(0.0, 0.0, 0.0)
    b.pos = (700, 520)  # the user moved the real mouse
    assert m.move(1.0, 0.0, 0.01) is None
    assert not m.engaged and events[-1] == ("disengage", {"reason": "mouse moved by hand"})
    assert b.sets == []


def test_segment_end_disengages():
    m, _, events = make()
    m.setLive(True)
    m.setLive(False)
    assert not m.engaged and events[-1] == ("disengage", {"reason": "segment ended"})


def test_clicks_off_by_default():
    m, b, events = make()
    m.setLive(True)
    assert m.click() is None and b.leftClicks == 0
    assert [e for e, _ in events] == ["engage"]


def test_clicks_when_enabled_and_engaged_only():
    m, b, events = make({"clicks": True}, pos=(300, 400))
    assert m.click() is None  # not live yet
    m.setLive(True)
    assert m.click() == {"kind": "left", "x": 300, "y": 400, "blocked": False}
    assert b.leftClicks == 1 and events[-1] == ("click", {"kind": "left", "x": 300, "y": 400, "blocked": False})
    m.disengage("test")
    assert m.click() is None and b.leftClicks == 1


def test_clicks_on_biogui_windows_are_blocked_and_logged():
    m, b, events = make({"clicks": True}, ownWindowPid=1234)
    m.setLive(True)
    assert m.click()["blocked"] is True
    assert b.leftClicks == 0 and m.blockedClicks == 1 and events[-1][1]["blocked"] is True


# ---------- the module, with the OS calls faked ----------


def test_module_drives_the_fake_mouse(qapp, tmp_path, monkeypatch):
    """Real controller, fake BIOGUI and fake Win32Mouse: the pointer moves only in the free segment, logged."""
    from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from biogui.modules.center_out import controller as controllerModule
    from biogui.utils import SigData
    from tests.test_closed_loop import fake_stream, write_decoder

    backend = FakeBackend(pos=(960, 540))
    monkeypatch.setattr(controllerModule, "Win32Mouse", lambda: backend)
    seen = []  # (task state kind, pointer) each frame
    # no real UI Automation scans and no real windows on screen: record what would be placed
    from biogui.modules.center_out import dock as dockModule, uia_targets

    class FakeScanner:
        def __init__(self, ownPid, refresh_s):
            self.targets, self.stopped = [], False
            scanners.append(self)

        def start(self):
            pass

        def stop(self):
            self.stopped = True

    scanners, placed = [], []
    monkeypatch.setattr(uia_targets, "TargetScanner", FakeScanner)
    monkeypatch.setattr(dockModule, "placePhysical", lambda w, *rect: placed.append((type(w).__name__, rect)))

    class FakeStreaming(QObject):
        rawSignalsReady = Signal(list)
        sigInfo = {"emg": {}, "ts": {}}
        filePath = str(tmp_path / "rec" / "s")

        def setTrigger(self, value):
            pass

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

    # constant velocity right: the pointer drifts right during the free segment
    decoderPath = write_decoder(tmp_path / "d.json", coef=[[0, 0], [0, 0]], intercept=[0.5, 0.0])
    cfg = dict(FREE, duration_s=1.5, decoder=dict(FREE["decoder"], path=decoderPath),
               systemMouse={"enabled": True, "speed_px_s": 400})
    cfgPath = tmp_path / "cfg.json"
    cfgPath.write_text(json.dumps(cfg))

    ctrl = FakeStreaming()
    main, win = FakeMain({"gapwatch": ctrl}), Win()
    module = controllerModule.CenterOutController(fullScreen=False, fallbackDir=str(tmp_path))
    module.subscribe(main, win)
    assert module.configWidget.loadConfig(str(cfgPath))
    module.configWidget.setEnabledChecked(True)

    emg, ts = fake_stream(12000)
    i = {"n": 0}

    def send():
        n = i["n"]
        if (n + 1) * 40 <= len(ts):
            ctrl.rawSignalsReady.emit([SigData("emg", emg[n * 200 : (n + 1) * 200], time.time()),
                                       SigData("ts", ts[n * 40 : (n + 1) * 40].reshape(-1, 1), time.time())])
            i["n"] += 1
        if module._runner is not None and module._stateMachine is not None and module._stateMachine.segments:
            seen.append((module._stateMachine.segments[-1].kind, backend.pos))

    main.streamingStarted.emit()
    assert module._mouse is not None and not module._mouse.engaged  # armed, hands off on the START screen
    pump = QTimer()
    pump.timeout.connect(send)
    pump.start(50)
    loop = QEventLoop()
    watch = QTimer()
    watch.timeout.connect(lambda: None if module.running else loop.quit())
    watch.start(50)
    QTimer.singleShot(20000, loop.quit)
    loop.exec()
    pump.stop()
    watch.stop()
    assert not module.running and module._mouse is None
    main.streamingStopped.emit()

    assert all(pos == (960, 540) for kind, pos in seen if kind == "start")
    assert backend.pos[0] > 960 + 200 and backend.pos[1] == 540  # ~0.5 * 400 px/s for ~1.5 s, rightwards
    assert backend.leftClicks == 0
    session = json.loads(open(module.logger.jsonPath, encoding="utf-8").read())
    events = [e["event"] for e in session["systemMouseEvents"]]
    assert events == ["engage", "disengage"]
    assert session["systemMouseEvents"][0]["trial"] == 1  # engaged in the free segment, not on START
    assert session["config"]["systemMouse"]["clicks"] is False
    # the edge dock was placed against the right edge, and everything was closed and stopped at the end
    docks = [rect for kind, rect in placed if kind == "DockWindow"]
    assert docks and docks[0][0] + docks[0][2] == 1920
    assert scanners and scanners[0].stopped and module._dockWin is None and module._scanner is None
