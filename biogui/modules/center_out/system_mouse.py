"""
System mouse: the live decoder drives the Windows mouse pointer (opt-in, free_cursor only).

With "systemMouse": {"enabled": true, ...} in a free_cursor config, the decoded velocity
(after the decoder's smoothing, dead zone and gain, see sources.DecodedSource) also moves
the operating system's pointer, and, with "clicks": true, each decoder click is a left
click where the pointer is.

Pointer assistance (pointer_assist.py, on by default with the system mouse):
- a click-type dock ("dock": "edge", "lazy" or "off"): clench on Double, Right, Drag or
  Scroll and the next clench double-clicks, right-clicks, grabs (and the one after drops),
  or scrolling runs until a clench (the pointer holds still, the decoded velocity scrolls);
- snapping: a click goes to the clickable item under the pointer, else to the centre of the
  nearest one within snapRadius_px (the pointer jumps there), from UI Automation
  (uia_targets.py) and the dock's buttons;
- a sticky slowdown: the pointer moves at `sticky` x speed over an item (not over large ones).

Safety:
- mouse control only while the free segment is live, never on the START screen (the
  decoder calibrates there) or after the end;
- Escape, pressed in any window (polled with GetAsyncKeyState), disengages at once; so
  does moving the real mouse (the pointer is found more than takeover_px from where it
  was put). Only the M key in the task window engages it again;
- clicks are off unless "clicks": true, never land on BIOGUI's own windows (the task
  window or the main window: they are logged as blocked), and the pointer holds still
  while a clench is detected, as the on-screen cursor does;
- a drag's button is released on any disengage, and a drop is never blocked, so the left
  button is never left held down;
- Windows refuses pointer moves and clicks from an ordinary program while a protected window
  (one with higher rights, e.g. the On-Screen Keyboard, Task Manager) is in front. Then the
  mouse stays engaged but "blocked": a refused move or click is logged ("blocked" /
  "unblocked" events, clicks with "refused"), the hand-takeover check pauses (the pointer did
  not go where it was put) and the status says so. Running BIOGUI as administrator lifts it;
- the pointer is clamped to the desktop (all screens);
- every engage, disengage, click (kind, snapped item), dock pick and scroll is logged in the
  session file ("systemMouseEvents").

ctypes and user32 for the pointer; snapping needs the "uiautomation" package (without it the
dock still works and clicks go where the pointer is). Pure Python apart from the Win32Mouse
backend and uia_targets.py, which tests replace with fakes.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Callable

from .pointer_assist import ClickModes, LazyDock, Target, capture, dockTargets, edgeDock, stickyGain

# Defaults of the "systemMouse" config block (see config.py); the pointer-assist keys: pointer_assist.py
SYSTEM_MOUSE_DEFAULTS = {"enabled": False, "clicks": False, "speed_px_s": 800.0, "takeover_px": 40,
                         "taskWindow": "small",
                         "dock": "edge",            # click-type dock: "edge", "lazy" (follows the pointer lazily) or "off"
                         "dockEdge": "right",       # edge dock: which screen edge
                         "dockButton_px": 110,      # side of a dock button (physical pixels)
                         "lazyRadius_px": 350,      # lazy dock: hops only once the pointer is farther than this
                         "snapRadius_px": 60,       # bubble clicks: snap to an item this close (0: off)
                         "sticky": 0.5,             # speed over an item (1: off)
                         "stickyMargin_px": 20,     # back to full speed over this distance around an item
                         "stickyMaxSize_px": 400,   # larger items (text areas, panes) are not sticky
                         "scrollSpeed": 8.0,        # scroll mode: notches per second at a velocity of 1
                         "targetRefresh_s": 0.4}    # UI Automation scan interval (uia_targets.py)
WHEEL_STEP = 40  # scroll in thirds of a notch (120), so slow scrolling is smooth
TASK_WINDOW_MODES = ("small", "normal")
SMALL_WINDOW_PX = 240  # side of the task window in system-mouse mode ("taskWindow": "small")

VK_ESCAPE = 0x1B
MAX_STEP_S = 0.1  # a frame gap longer than this (a stall) moves the pointer as if 0.1 s had passed


def velocityToPixels(vx: float, vy: float, dt: float, speed_px_s: float) -> tuple[float, float]:
    """
    Pixels to move for a velocity (workspace units per second, y up) held for dt seconds.

    speed_px_s is the pointer speed, in pixels per second, of a velocity of 1 workspace
    unit per second; screen y points down, so y is flipped.
    """
    dt = min(max(dt, 0.0), MAX_STEP_S)
    return vx * speed_px_s * dt, -vy * speed_px_s * dt


def clampToBounds(x: float, y: float, bounds: tuple[int, int, int, int]) -> tuple[float, float]:
    """Clamp a pointer position to bounds = (left, top, right, bottom), right and bottom excluded."""
    left, top, right, bottom = bounds
    return min(max(x, left), right - 1), min(max(y, top), bottom - 1)


class Win32Mouse:
    """The Windows pointer through user32 (ctypes)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("The system mouse needs Windows.")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        from ctypes import wintypes

        class POINT(ctypes.Structure):
            _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.c_size_t)]

        class _U(ctypes.Union):  # INPUT's union; the keyboard / hardware members are no larger on x64
            _fields_ = [("mi", MOUSEINPUT), ("_pad", ctypes.c_byte * 32)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self._POINT, self._MOUSEINPUT, self._INPUT = POINT, MOUSEINPUT, INPUT
        u = self._user32
        u.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
        u.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        u.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        u.SendInput.restype = wintypes.UINT
        u.GetAsyncKeyState.argtypes = [ctypes.c_int]
        u.GetAsyncKeyState.restype = ctypes.c_short
        u.GetSystemMetrics.argtypes = [ctypes.c_int]
        u.WindowFromPoint.argtypes = [POINT]
        u.WindowFromPoint.restype = wintypes.HWND
        u.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        u.GetAncestor.restype = wintypes.HWND
        u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]

    def cursorPos(self) -> tuple[int, int]:
        p = self._POINT()
        if not self._user32.GetCursorPos(ctypes.byref(p)):
            raise OSError(ctypes.get_last_error(), "GetCursorPos failed")
        return p.x, p.y

    def setCursorPos(self, x: int, y: int) -> bool:
        """False when Windows refused (a protected window such as the on-screen keyboard is in front)."""
        return bool(self._user32.SetCursorPos(int(x), int(y)))

    @staticmethod
    def isAdmin() -> bool:
        """Whether BIOGUI runs as administrator (then protected windows let it move the pointer)."""
        try:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except (AttributeError, OSError):
            return False

    def _send(self, events: list[tuple[int, int]]) -> None:
        """Mouse events [(MOUSEEVENTF_* flag, mouseData)] in one SendInput call, where the pointer is."""
        inputs = (self._INPUT * len(events))()
        for i, (flag, data) in enumerate(events):
            inputs[i].type = 0  # INPUT_MOUSE
            inputs[i].u.mi = self._MOUSEINPUT(0, 0, data & 0xFFFFFFFF, flag, 0, 0)
        if self._user32.SendInput(len(events), inputs, ctypes.sizeof(self._INPUT)) != len(events):
            raise OSError(ctypes.get_last_error(), "SendInput failed")

    LEFTDOWN, LEFTUP, RIGHTDOWN, RIGHTUP, WHEEL, HWHEEL = 0x0002, 0x0004, 0x0008, 0x0010, 0x0800, 0x1000

    def leftClick(self) -> None:
        """Left button down then up, where the pointer is."""
        self._send([(self.LEFTDOWN, 0), (self.LEFTUP, 0)])

    def doubleClick(self) -> None:
        """Two left clicks in one go (well within the system's double-click time)."""
        self._send([(self.LEFTDOWN, 0), (self.LEFTUP, 0), (self.LEFTDOWN, 0), (self.LEFTUP, 0)])

    def rightClick(self) -> None:
        self._send([(self.RIGHTDOWN, 0), (self.RIGHTUP, 0)])

    def leftDown(self) -> None:
        self._send([(self.LEFTDOWN, 0)])

    def leftUp(self) -> None:
        self._send([(self.LEFTUP, 0)])

    def wheel(self, delta: int, horizontal: bool = False) -> None:
        """Scroll by delta (120 = one notch; vertical: + up, horizontal: + right)."""
        self._send([(self.HWHEEL if horizontal else self.WHEEL, int(delta))])

    def screenBounds(self) -> tuple[int, int, int, int]:
        """The virtual desktop (all screens): (left, top, right, bottom), right and bottom excluded."""
        m = self._user32.GetSystemMetrics
        left, top = m(76), m(77)  # SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN
        return left, top, left + m(78), top + m(79)  # SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN

    def keyDown(self, vk: int) -> bool:
        """Whether a key is down now, whichever window has the focus."""
        return bool(self._user32.GetAsyncKeyState(vk) & 0x8000)

    def windowProcessAt(self, x: int, y: int) -> int | None:
        """Id of the process owning the top-level window under (x, y), or None."""
        from ctypes import wintypes
        hwnd = self._user32.WindowFromPoint(self._POINT(int(x), int(y)))
        if not hwnd:
            return None
        hwnd = self._user32.GetAncestor(hwnd, 2) or hwnd  # GA_ROOT
        pid = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value or None


class SystemMouse:
    """
    Drives the system pointer from the decoded velocity, with the safety rules above.

    Parameters
    ----------
    settings : dict
        The validated "systemMouse" config block.
    backend : object
        Win32Mouse or a fake with the same methods.
    onEvent : callable
        Called with (event, fields) for each engage, disengage and click (the session log).
    ownPid : int
        Clicks on windows of this process are blocked (BIOGUI itself).
    targets : callable
        Returns the clickable items on screen now (uia_targets.TargetScanner.targets), for
        snapping and the sticky slowdown; None: no items (the dock's buttons still snap).
    """

    def __init__(self, settings: dict, backend, onEvent: Callable[[str, dict], None] | None = None,
                 ownPid: int | None = None, targets: Callable[[], list[Target]] | None = None) -> None:
        self.settings = {**SYSTEM_MOUSE_DEFAULTS, **settings}
        self._backend = backend
        self._onEvent = onEvent or (lambda event, fields: None)
        self._ownPid = os.getpid() if ownPid is None else ownPid
        self._targets = targets or (lambda: [])
        self._engaged = False
        self._live = False  # the task's free segment is running
        self._userStopped = False  # disengaged by Escape or a hand on the mouse: only M re-engages
        self._pos: tuple[float, float] | None = None  # sub-pixel position
        self._put: tuple[int, int] | None = None  # where the pointer was last found after a move
        self._tLast: float | None = None
        self._escDown = False
        self.clicks = 0
        self.blockedClicks = 0
        self.modes = ClickModes()
        s = self.settings
        self._lazy = LazyDock(s["dockButton_px"], s["lazyRadius_px"]) if s["dock"] == "lazy" else None
        self._dock: dict[str, tuple[int, int, int, int]] = {}
        self.captured: Target | None = None  # the item a click would go to now (for the ring on screen)
        self._wheel = [0.0, 0.0]  # scroll mode: wheel deltas not sent yet (vertical, horizontal)
        self._scrolled = [0, 0]  # sent since scrolling began (logged when it ends)
        self.blocked = False  # Windows refused the last pointer move or click (a protected window in front)
        isAdmin = getattr(backend, "isAdmin", None)
        self.admin = bool(isAdmin()) if callable(isAdmin) else False

    def _setBlocked(self, blocked: bool, what: str) -> None:
        if blocked != self.blocked:
            self.blocked = blocked
            self._event("blocked" if blocked else "unblocked", what=what, admin=self.admin)

    # ---------- the dock ----------

    def dockRects(self) -> dict[str, tuple[int, int, int, int]]:
        """The dock's buttons now {name: (left, top, right, bottom)}, physical pixels; {} without a dock."""
        s = self.settings
        if s["dock"] == "edge" and not self._dock:
            self._dock = edgeDock(self._backend.screenBounds(), s["dockEdge"], s["dockButton_px"])
        return self._dock

    def _updateLazyDock(self, x: float, y: float, t: float) -> None:
        if self._lazy is not None and self._lazy.update(x, y, t, self._backend.screenBounds()):
            self._dock = self._lazy.rects()

    def _allTargets(self) -> list[Target]:
        return dockTargets(self.dockRects()) + list(self._targets())

    def selectMode(self, button: str, via: str = "mouse") -> str:
        """Pick a click type without a clench (a real mouse click on the dock). Returns the mode now on."""
        if self.modes.scrolling:
            self._endScroll(via)
        mode = self.modes.select(button)
        self._event("mode", button=button, mode=mode, via=via)
        return mode

    def _dockButtonAt(self, x: float, y: float) -> str | None:
        for name, (l, t, r, b) in self.dockRects().items():
            if l <= x < r and t <= y < b:
                return name
        return None

    @property
    def engaged(self) -> bool:
        return self._engaged

    @property
    def clicksEnabled(self) -> bool:
        return bool(self.settings["clicks"])

    def _event(self, event: str, **fields) -> None:
        self._onEvent(event, fields)

    # ---------- engage / disengage ----------

    def setLive(self, live: bool) -> None:
        """The free segment started (True) or ended (False). Engages on start unless the user stopped it."""
        if live == self._live:
            return
        self._live = live
        if live and not self._userStopped:
            self.engage("segment live")
        elif not live:
            self.disengage("segment ended")

    def engage(self, reason: str) -> bool:
        """Take the pointer from where it is now. Only while the free segment is live."""
        if self._engaged or not self._live:
            return False
        x, y = self._backend.cursorPos()
        self._pos, self._put, self._tLast = (float(x), float(y)), (x, y), None
        self._engaged, self._userStopped = True, False
        self._event("engage", reason=reason, x=x, y=y, admin=self.admin)
        return True

    def disengage(self, reason: str, byUser: bool = False) -> bool:
        """Let go of the pointer at once (byUser: stays off until M in the task window)."""
        if byUser:
            self._userStopped = True
        if not self._engaged:
            return False
        self._engaged = False
        if self.modes.holding:  # never leave the left button down
            try:
                self._backend.leftUp()
                self._event("click", kind="up", reason="released on disengage")
            except OSError:
                self._event("click", kind="up", reason="released on disengage", refused=True)
        if self.modes.scrolling:
            self._endScroll("disengage")
        self.modes.reset()
        self.captured = None
        self.blocked = False
        self._event("disengage", reason=reason)
        return True

    def toggle(self) -> None:
        """M in the task window."""
        if self._engaged:
            self.disengage("M key", byUser=True)
        else:
            self._userStopped = False
            self.engage("M key")

    def pollEscape(self) -> bool:
        """Escape pressed anywhere (down edge): disengage. True if this call disengaged."""
        down = self._backend.keyDown(VK_ESCAPE)
        pressed = down and not self._escDown
        self._escDown = down
        return pressed and self.disengage("Escape", byUser=True)

    # ---------- moving and clicking ----------

    def move(self, vx: float, vy: float, t: float, frozen: bool = False) -> tuple[int, int] | None:
        """
        Integrate the velocity (workspace units per second, y up) from the last call to t
        (seconds) and put the pointer there. Returns the pointer position, or None when not
        engaged. A pointer moved by hand (takeover_px away from where it was put) disengages,
        except while Windows is refusing the moves (blocked): then it carries on from wherever
        the pointer is.
        """
        if not self._engaged:
            return None
        found = self._backend.cursorPos()
        if self.blocked:
            self._pos, self._put = (float(found[0]), float(found[1])), found
        elif self._put is not None and max(abs(found[0] - self._put[0]), abs(found[1] - self._put[1])) \
                > self.settings["takeover_px"]:
            self.disengage("mouse moved by hand", byUser=True)
            return None
        dt = 0.0 if self._tLast is None else t - self._tLast
        self._tLast = t
        self._updateLazyDock(found[0], found[1], t)
        s = self.settings
        if self.modes.scrolling:  # the pointer holds still; the velocity scrolls
            if not frozen and dt > 0:
                self._scroll(vx, vy, dt)
            self.captured = None
            return found
        if frozen or dt <= 0:
            return found
        targets = self._allTargets()
        gain = stickyGain(self._pos[0], self._pos[1], targets, s["sticky"], s["stickyMargin_px"],
                          s["stickyMaxSize_px"])
        dx, dy = velocityToPixels(vx * gain, vy * gain, dt, s["speed_px_s"])
        x, y = clampToBounds(self._pos[0] + dx, self._pos[1] + dy, self._backend.screenBounds())
        self.captured = capture(x, y, targets, s["snapRadius_px"])[0]
        target = (int(round(x)), int(round(y)))
        if target != found:
            refused = self._backend.setCursorPos(*target) is False
            self._setBlocked(refused, "move")
            found = self._backend.cursorPos()  # Windows may move it (gaps between screens)
            if refused:  # start again from where the pointer really is
                self._pos, self._put = (float(found[0]), float(found[1])), found
                return found
        self._put = found
        # keep the fraction of a pixel unless Windows moved the pointer elsewhere
        self._pos = (x, y) if found == target else (float(found[0]), float(found[1]))
        return found

    def _scroll(self, vx: float, vy: float, dt: float) -> None:
        """Scroll mode: accumulate the velocity as wheel movement and send it in WHEEL_STEP units."""
        rate = self.settings["scrollSpeed"] * 120 * min(dt, 0.1)  # wheel units at a velocity of 1
        for i, (v, horizontal) in enumerate(((vy, False), (vx, True))):
            self._wheel[i] += v * rate
            steps = int(self._wheel[i] / WHEEL_STEP)
            if steps:
                delta = steps * WHEEL_STEP
                self._wheel[i] -= delta
                try:
                    self._backend.wheel(delta, horizontal=horizontal)
                except OSError:  # refused: dropped
                    self._setBlocked(True, "scroll")
                    continue
                self._setBlocked(False, "scroll")
                self._scrolled[i] += delta

    def _endScroll(self, reason: str) -> None:
        self._event("scroll", vertical=self._scrolled[0], horizontal=self._scrolled[1], reason=reason)
        self._wheel, self._scrolled = [0.0, 0.0], [0, 0]

    def click(self) -> dict | None:
        """
        A decoder click (a clench). Over a dock button: picks that click type. Elsewhere: the
        current click type (pointer_assist.ClickModes), snapped to the nearest clickable item
        (moving the pointer to its centre) unless the pointer is on one already, if clicks
        are on, the pointer is engaged and the click does not land on BIOGUI's own windows.
        Returns the logged event's fields, or None.
        """
        if not self._engaged or not self.clicksEnabled:
            return None
        x, y = self._backend.cursorPos()
        button = self._dockButtonAt(x, y)
        if button is not None:
            mode = self.modes.select(button)
            fields = {"x": x, "y": y, "button": button, "mode": mode}
            self._event("mode", **fields)
            return fields
        action = self.modes.action()
        if action == "scrollEnd":
            self._endScroll("clench")
            fields = {"x": x, "y": y}
            self._event("mode", button=None, mode="left", **fields)
            return fields
        target, inside = (None, False) if action == "up" else capture(x, y, self._targets(), self.settings["snapRadius_px"])
        fields = {"kind": action, "x": x, "y": y}
        if target is not None:
            fields.update(target=target.name[:80], targetType=target.kind)
            if not inside:
                cx, cy = target.center
                if self._backend.setCursorPos(cx, cy) is False:
                    self._setBlocked(True, "snap")
                x, y = self._backend.cursorPos()
                self._pos, self._put = (float(x), float(y)), (x, y)
                fields.update(snappedX=x, snappedY=y)
        pid = self._backend.windowProcessAt(x, y)
        # a drop always releases the button, wherever it is (never leave it held down)
        blocked = action != "up" and pid is not None and pid == self._ownPid
        if blocked:
            self.blockedClicks += 1
            if action == "down":  # nothing grabbed: stay in drag mode, waiting to grab
                self.modes.holding = False
                self.modes.mode = "drag"
        else:
            try:
                getattr(self._backend, {"left": "leftClick", "double": "doubleClick", "right": "rightClick",
                                        "down": "leftDown", "up": "leftUp"}[action])()
                self.clicks += 1
                self._setBlocked(False, "click")
            except OSError:  # Windows refused the input (a protected window in front)
                fields["refused"] = True
                self._setBlocked(True, "click")
                if action == "down":  # nothing grabbed: stay waiting to grab
                    self.modes.holding, self.modes.mode = False, "drag"
                elif action == "up":  # still held: the next clench (or a disengage) releases it
                    self.modes.holding, self.modes.mode = True, "drag"
        fields["blocked"] = blocked
        self._event("click", **fields)
        return fields
