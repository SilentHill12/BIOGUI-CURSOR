"""
Clickable items on screen from Windows UI Automation, for the system mouse's snapping
(pointer_assist.py).

A background thread scans the foreground window and the taskbar every refresh_s seconds for
enabled, on-screen controls a click acts on (buttons, links, menu items, check boxes, radio
buttons, list / tree / tab items, combo boxes, split buttons, text fields), with their screen
rectangles in physical pixels (BIOGUI's process is DPI aware, as GetCursorPos). The decoder
loop only reads the last list (`targets`), never waits for a scan. BIOGUI's own windows are
skipped (its dock adds its buttons itself). Needs the "uiautomation" package (and comtypes);
without it, or off Windows, the list stays empty and the pointer works without snapping.

Apps that draw their own interface without accessibility information (games, canvas-based
pages, remote desktops) give no items. Chromium-based windows may expose only a few items
until their accessibility tree is switched on by a client asking for it.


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
import logging
import threading
import time

from .pointer_assist import Target

_logger = logging.getLogger(__name__)

# UI Automation control type ids -> names (UIA_*ControlTypeId)
CLICKABLE = {50000: "Button", 50002: "CheckBox", 50003: "ComboBox", 50004: "Edit", 50005: "Hyperlink",
             50007: "ListItem", 50011: "MenuItem", 50013: "RadioButton", 50019: "TabItem", 50024: "TreeItem",
             50031: "SplitButton"}
UIA_BOUNDING_RECT, UIA_CONTROL_TYPE, UIA_NAME, UIA_IS_ENABLED, UIA_IS_OFFSCREEN = 30001, 30003, 30005, 30010, 30022
TREE_SCOPE_DESCENDANTS = 4
MIN_SIZE_PX = 6
MAX_SCREEN_FRACTION = 0.5  # larger items (whole panes) are not click targets


class TargetScanner:
    """
    Parameters
    ----------
    ownPid : int
        BIOGUI's process: its windows are not scanned.
    refresh_s : float
        Time between scans.
    """

    def __init__(self, ownPid: int, refresh_s: float = 0.4) -> None:
        self.ownPid = ownPid
        self.refresh_s = refresh_s
        self._targets: list[Target] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.scans = 0
        self.lastScan_ms = 0.0
        self.error: str | None = None

    @property
    def targets(self) -> list[Target]:
        return self._targets  # replaced whole by the scan thread, so reading it is safe

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="uia-targets", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        try:
            import uiautomation.uiautomation as auto
        except ImportError as e:  # the pointer works without snapping
            self.error = f"uiautomation not installed ({e}): no snapping"
            _logger.warning(self.error)
            return
        with auto.UIAutomationInitializerInThread():
            ua = auto._AutomationClient.instance().IUIAutomation
            cond = None
            for ct in CLICKABLE:
                c = ua.CreatePropertyCondition(UIA_CONTROL_TYPE, ct)
                cond = c if cond is None else ua.CreateOrCondition(cond, c)
            cond = ua.CreateAndCondition(cond, ua.CreatePropertyCondition(UIA_IS_OFFSCREEN, False))
            cond = ua.CreateAndCondition(cond, ua.CreatePropertyCondition(UIA_IS_ENABLED, True))
            cache = ua.CreateCacheRequest()
            for p in (UIA_BOUNDING_RECT, UIA_CONTROL_TYPE, UIA_NAME):
                cache.AddProperty(p)
            user32 = ctypes.windll.user32
            screenW, screenH = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)  # virtual screen
            maxArea = MAX_SCREEN_FRACTION * screenW * screenH
            while not self._stop.is_set():
                t0 = time.perf_counter()
                try:
                    self._targets = self._scan(ua, cond, cache, user32, maxArea)
                    self.error = None
                except Exception as e:  # noqa: BLE001  (a window closing mid-scan, an app not answering)
                    self.error = repr(e)
                self.scans += 1
                self.lastScan_ms = 1000 * (time.perf_counter() - t0)
                self._stop.wait(max(self.refresh_s - (time.perf_counter() - t0), 0.05))

    def _scan(self, ua, cond, cache, user32, maxArea) -> list[Target]:
        roots = []
        fg = user32.GetForegroundWindow()
        if fg and self._pidOf(user32, fg) != self.ownPid:
            roots.append(fg)
        tray = user32.FindWindowW("Shell_TrayWnd", None)
        if tray and tray != fg:
            roots.append(tray)
        out = []
        for hwnd in roots:
            arr = ua.ElementFromHandle(hwnd).FindAllBuildCache(TREE_SCOPE_DESCENDANTS, cond, cache)
            for i in range(arr.Length):
                e = arr.GetElement(i)
                r = e.CachedBoundingRectangle
                w, h = r.right - r.left, r.bottom - r.top
                if w < MIN_SIZE_PX or h < MIN_SIZE_PX or w * h > maxArea:
                    continue
                out.append(Target(r.left, r.top, r.right, r.bottom, name=e.CachedName or "",
                                  kind=CLICKABLE.get(e.CachedControlType, str(e.CachedControlType))))
        return out

    @staticmethod
    def _pidOf(user32, hwnd) -> int:
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value
