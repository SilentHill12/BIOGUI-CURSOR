"""Pointer assistance for the system mouse: snapping, sticky slowdown, click types, dock (pointer_assist.py)."""

import pytest

from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.pointer_assist import (
    DOCK_BUTTONS, FREEZE_S, HOP_AFTER_S, ClickModes, LazyDock, Target, blockDock, capture, edgeDock, stickyGain,
)
from biogui.modules.center_out.system_mouse import SYSTEM_MOUSE_DEFAULTS, WHEEL_STEP, SystemMouse
from tests.test_system_mouse import FREE, FakeBackend

BTN = Target(100, 100, 140, 120, name="OK", kind="Button")
BIG = Target(0, 300, 1000, 900, name="text", kind="Edit")


class Backend(FakeBackend):
    """FakeBackend with the other mouse actions recorded."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.actions = []

    def leftClick(self):
        super().leftClick()
        self.actions.append(("left", self.pos))

    def doubleClick(self):
        self.actions.append(("double", self.pos))

    def rightClick(self):
        self.actions.append(("right", self.pos))

    def leftDown(self):
        self.actions.append(("down", self.pos))

    def leftUp(self):
        self.actions.append(("up", self.pos))

    def wheel(self, delta, horizontal=False):
        self.actions.append(("hwheel" if horizontal else "wheel", delta))


def make(settings=None, targets=(), **backend):
    events = []
    b = Backend(**backend)
    m = SystemMouse({**SYSTEM_MOUSE_DEFAULTS, "enabled": True, "clicks": True, **(settings or {})}, b,
                    onEvent=lambda e, f: events.append((e, f)), ownPid=1234, targets=lambda: list(targets))
    m.setLive(True)
    return m, b, events


# ---------- geometry ----------


def test_capture_inside_nearest_and_none():
    assert capture(110, 110, [BTN, BIG], 60) == (BTN, True)
    assert capture(170, 110, [BTN], 60) == (BTN, False)  # 31 px right of it
    assert capture(300, 110, [BTN], 60) == (None, False)
    assert capture(170, 110, [BTN], 0) == (None, False)  # snapping off
    small = Target(500, 500, 510, 510)
    assert capture(505, 505, [BIG, small], 60) == (small, True)  # the smallest item containing the point


def test_sticky_gain_ramps_and_skips_large_items():
    assert stickyGain(110, 110, [BTN], 0.5, 20, 400) == 0.5
    assert stickyGain(149, 110, [BTN], 0.5, 20, 400) == pytest.approx(0.5 + 0.5 * 10 / 20)
    assert stickyGain(300, 110, [BTN], 0.5, 20, 400) == 1.0
    assert stickyGain(500, 500, [BIG], 0.5, 20, 400) == 1.0  # larger than stickyMaxSize_px
    assert stickyGain(110, 110, [BTN], 1.0, 20, 400) == 1.0  # off


def test_edge_dock_is_flush_and_centred():
    for edge in ("right", "left", "top", "bottom"):
        r = edgeDock((0, 0, 1920, 1080), edge, 100, gap=8)
        assert list(r) == list(DOCK_BUTTONS)
        xs = {v[0] for v in r.values()} if edge in ("right", "left") else {v[1] for v in r.values()}
        assert xs == {{"right": 1820, "left": 0, "top": 0, "bottom": 980}[edge]}
    r = edgeDock((0, 0, 1920, 1080), "right", 100, gap=8)
    span = r["scroll"][3] - r["double"][1]
    assert r["double"][1] == (1080 - span) // 2


def test_lazy_dock_stays_while_near_and_hops_after_a_while_far():
    d = LazyDock(size=100, radius=300)
    bounds = (0, 0, 1920, 1080)
    assert d.update(500, 500, 0.0, bounds)  # placed near the pointer at the start
    first = d.origin
    side = d.side
    cx, cy = first[0] + side / 2, first[1] + side / 2
    assert not (first[0] <= 500 < first[0] + side and first[1] <= 500 < first[1] + side)  # not under the pointer
    # moving onto the dock never moves it
    for k, t in enumerate(range(2, 40)):
        assert not d.update(cx, cy, t * 0.1, bounds)
    assert d.origin == first
    # far away: only after HOP_AFTER_S, and not again for FREEZE_S
    t0 = 10.0
    assert not d.update(1700, 900, t0, bounds)
    assert not d.update(1700, 900, t0 + HOP_AFTER_S * 0.9, bounds)
    assert d.update(1700, 900, t0 + HOP_AFTER_S, bounds) and d.hops == 1
    assert d.origin != first
    o = d.origin
    assert 0 <= o[0] and o[0] + side <= 1920 and 0 <= o[1] and o[1] + side <= 1080
    assert not d.update(100, 100, t0 + HOP_AFTER_S + FREEZE_S * 0.5, bounds)  # frozen right after a hop
    assert set(d.rects()) == set(DOCK_BUTTONS)
    assert blockDock((0, 0), 50, gap=10)["scroll"] == (60, 60, 110, 110)


# ---------- click types ----------


def test_click_modes():
    c = ClickModes()
    assert c.action() == "left" and c.mode == "left"
    assert c.select("double") == "double" and c.action() == "double" and c.mode == "left"
    assert c.select("right") == "right" and c.select("right") == "left"  # picking it again turns it off
    c.select("drag")
    assert c.action() == "down" and c.holding and c.mode == "drag"
    assert c.select("right") == "drag"  # mid-drag: the dock does not change the mode
    assert c.action() == "up" and not c.holding and c.mode == "left"
    c.select("scroll")
    assert c.scrolling and c.action() == "scrollEnd" and c.mode == "left"
    with pytest.raises(ValueError):
        c.select("left")


def put(m, b, pos):
    """Move the fake pointer as the decoder would (setting b.pos alone looks like a hand on the mouse)."""
    b.pos = pos
    m._put, m._pos = pos, (float(pos[0]), float(pos[1]))


def dockCentre(m, name):
    l, t, r, b = m.dockRects()[name]
    return (l + r) // 2, (t + b) // 2


def test_dock_picks_then_clicks_and_the_dock_itself_never_clicks():
    m, b, events = make()
    b.pos = dockCentre(m, "double")
    assert m.click()["mode"] == "double" and b.actions == []  # handled by BIOGUI, not sent to Windows
    b.pos = (300, 300)
    assert m.click()["kind"] == "double" and b.actions == [("double", (300, 300))]
    assert m.click()["kind"] == "left"  # back to left after one
    b.pos = dockCentre(m, "right")
    m.click()
    b.pos = (300, 300)
    m.click()
    assert b.actions[-1] == ("right", (300, 300))
    assert [e for e, _ in events].count("mode") == 2


def test_drag_grabs_and_drops_and_never_leaves_the_button_down():
    m, b, events = make()
    b.pos = dockCentre(m, "drag")
    m.click()
    put(m, b, (300, 300))
    assert m.click()["kind"] == "down"
    m.move(0.5, 0.0, 0.0)
    m.move(0.5, 0.0, 0.1)  # carries it 0.5 * 800 * 0.1 = 40 px right
    assert m.click()["kind"] == "up" and b.actions[-1] == ("up", (340, 300))
    # grab, then Escape / disengage: the button is released
    b.pos = dockCentre(m, "drag")
    m.click()
    put(m, b, (300, 300))
    m.click()
    m.disengage("test", byUser=True)
    assert b.actions[-1] == ("up", (300, 300)) and m.modes.mode == "left" and not m.modes.holding


def test_drop_over_biogui_still_releases_and_a_blocked_grab_keeps_waiting():
    m, b, _ = make(ownWindowPid=1234)  # every point is over BIOGUI here
    b.pos = dockCentre(m, "drag")
    m.click()
    b.pos = (300, 300)
    assert m.click()["blocked"] and b.actions == [] and m.modes.mode == "drag" and not m.modes.holding
    b.windowPid = None
    m.click()  # grabs now
    b.windowPid = 1234
    assert m.click()["blocked"] is False and b.actions[-1][0] == "up"


def test_scroll_mode_holds_the_pointer_and_scrolls():
    m, b, events = make({"scrollSpeed": 10.0})
    b.pos = dockCentre(m, "scroll")
    m.click()
    put(m, b, (500, 500))
    m.move(0.0, 0.5, 0.0)
    for k in range(1, 11):  # 1 s of velocity 0.5 up: 0.5 * 10 notches/s * 120 = 600 wheel units
        m.move(0.0, 0.5, k * 0.1)
    assert b.pos == (500, 500) and b.sets == []  # the pointer held still
    wheel = sum(d for a, d in b.actions if a == "wheel")
    assert 600 - WHEEL_STEP <= wheel <= 600 and all(d % WHEEL_STEP == 0 for a, d in b.actions)
    assert not any(a == "hwheel" for a, _ in b.actions)
    m.click()  # a clench ends scrolling and does not click
    assert m.modes.mode == "left" and not any(a == "left" for a, _ in b.actions)
    assert events[-2][0] == "scroll" and events[-2][1]["vertical"] == wheel


# ---------- snapping and stickiness through SystemMouse ----------


def test_click_snaps_to_a_nearby_item_and_stays_inside_one():
    m, b, events = make(targets=[BTN])
    b.pos = (170, 110)  # 31 px from the button
    f = m.click()
    assert b.actions == [("left", BTN.center)] and f["target"] == "OK" and f["snappedX"] == BTN.center[0]
    b.pos = (105, 104)  # inside: clicks where the pointer is
    m.click()
    assert b.actions[-1] == ("left", (105, 104))
    b.pos = (400, 400)  # nothing near
    f = m.click()
    assert b.actions[-1] == ("left", (400, 400)) and "target" not in f


def test_sticky_slows_the_pointer_over_items_and_tracks_the_captured_item():
    m, b, _ = make(targets=[BTN], pos=(105, 110))
    m.move(0.1, 0.0, 0.0)
    m.move(0.1, 0.0, 0.1)  # 0.1 * 800 * 0.1 = 8 px, halved over the button
    assert b.pos == (109, 110) and m.captured == BTN
    far, b2, _ = make(targets=[BTN], pos=(600, 600))
    far.move(0.1, 0.0, 0.0)
    far.move(0.1, 0.0, 0.1)
    assert b2.pos == (608, 600) and far.captured is None


def test_lazy_dock_follows_through_system_mouse():
    m, b, _ = make({"dock": "lazy", "lazyRadius_px": 200}, pos=(300, 300))
    m.move(0, 0, 0.0)
    first = dict(m.dockRects())
    assert set(first) == set(DOCK_BUTTONS)
    put(m, b, (1700, 900))
    m.move(0, 0, 0.1)
    m.move(0, 0, 0.1 + HOP_AFTER_S + FREEZE_S)  # past the freeze after placement and the hop delay
    m.move(0, 0, 0.2 + HOP_AFTER_S + FREEZE_S)
    assert m.dockRects() != first


def test_no_dock():
    m, b, _ = make({"dock": "off"})
    assert m.dockRects() == {}


# ---------- config ----------


@pytest.mark.parametrize("change", [{"dock": "middle"}, {"dockEdge": "centre"}, {"snapRadius_px": -1},
                                    {"sticky": 0}, {"scrollSpeed": 0}, {"dockButton_px": 5.5},
                                    {"targetRefresh_s": 0}])
def test_config_rejects_bad_assist_settings(change):
    out, err = validateCenterOutConfig(dict(FREE, systemMouse={"enabled": True, **change}))
    assert out is None and next(iter(change)) in err


def test_config_assist_defaults():
    out, err = validateCenterOutConfig(dict(FREE, systemMouse={"enabled": True, "dock": "lazy"}))
    assert err == "" and out["systemMouse"]["dock"] == "lazy" and out["systemMouse"]["snapRadius_px"] == 60


# ---------- a protected window in front (Windows refuses moves and clicks) ----------


class Refusing(Backend):
    """Backend whose moves and clicks Windows refuses while `refuse` is set (e.g. the On-Screen Keyboard in front)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.refuse = False

    def setCursorPos(self, x, y):
        if self.refuse:
            return False
        super().setCursorPos(x, y)
        return True

    def leftClick(self):
        if self.refuse:
            raise OSError(5, "SendInput failed")
        super().leftClick()

    def leftUp(self):
        if self.refuse:
            raise OSError(5, "SendInput failed")
        super().leftUp()


def makeRefusing(**backend):
    events = []
    b = Refusing(**backend)
    m = SystemMouse({**SYSTEM_MOUSE_DEFAULTS, "enabled": True, "clicks": True}, b,
                    onEvent=lambda e, f: events.append((e, f)), ownPid=1234)
    m.setLive(True)
    return m, b, events


def test_refused_moves_block_instead_of_looking_like_a_hand_and_recover():
    m, b, events = makeRefusing(pos=(500, 500))
    m.move(0.5, 0.0, 0.0)
    b.refuse = True
    for k in range(1, 21):  # 2 s of moving right: 800 px wanted, the pointer stays put
        m.move(0.5, 0.0, k * 0.1)
    assert m.engaged and m.blocked and b.pos == (500, 500)
    assert [e for e, _ in events].count("blocked") == 1
    b.pos = (700, 520)  # the pointer moves meanwhile (by hand, or the protected window): no takeover while blocked
    m.move(0.5, 0.0, 2.1)
    assert m.engaged
    b.refuse = False
    m.move(0.5, 0.0, 2.2)  # carries on from where the pointer is
    assert not m.blocked and b.pos == (740, 520) and events[-1][0] == "unblocked"
    b.pos = (900, 900)  # a real hand move is caught again
    m.move(0.0, 0.0, 2.3)
    assert not m.engaged and events[-1][1]["reason"] == "mouse moved by hand"


def test_refused_clicks_are_logged_and_a_refused_drop_keeps_holding():
    m, b, events = makeRefusing(pos=(300, 300))
    b.refuse = True
    f = m.click()
    assert f["refused"] and m.blocked and m.clicks == 0 and m.engaged
    b.refuse = False
    assert "refused" not in m.click() and not m.blocked and m.clicks == 1
    m.modes.select("drag")
    m.click()  # grabbed
    b.refuse = True
    assert m.click()["refused"] and m.modes.holding  # the drop was refused: still held
    b.refuse = False
    assert m.click()["kind"] == "up" and not m.modes.holding


def test_win32_is_admin():
    import sys
    if sys.platform != "win32":
        pytest.skip("Windows only")
    from biogui.modules.center_out.system_mouse import Win32Mouse
    w = Win32Mouse()
    assert isinstance(w.isAdmin(), bool)
