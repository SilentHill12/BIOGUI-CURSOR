"""
Pointer assistance for the system mouse (system_mouse.py): snapping to clickable items, a
sticky slowdown near them, click types beyond a left click, and the click-type dock.

All in screen pixels (physical, as GetCursorPos and UI Automation report them), pure Python,
no Qt and no Windows calls, so it can be tested on its own.

Snapping ("bubble" clicks): a click goes to the clickable item under the pointer (where the
pointer is), else to the centre of the nearest item within snapRadius_px, else where the
pointer is. A jittery pointer near a button still clicks it.

Sticky slowdown: the pointer's speed is multiplied by `sticky` (e.g. 0.5) over an item and
ramps back to full speed over stickyMargin_px around it, so it is easier to stop on one.
Items larger than stickyMaxSize_px (text areas, whole panes) are not sticky.

Click types (ClickModes): a clench is a left click, unless a mode was picked on the dock:
  double   the next clench double-clicks, then back to left
  right    the next clench right-clicks, then back to left
  drag     the next clench presses the left button (grab), the pointer moves, the clench
           after releases it (drop), then back to left. Holding the clench does not drag:
           the cursor is frozen while a clench is detected and the clench's EMG drowns
           the tongue's
  scroll   the pointer holds still and the decoded velocity scrolls (up/down, left/right)
           until the next clench, which only ends scrolling, then back to left
Picking the mode that is already on turns it off (back to left).

The dock: four buttons (Double, Right, Drag, Scroll). "edge": stacked flush against one
screen edge, where the pointer stops, so they are easy to hit; "lazy": a 2x2 block that
stays put while the pointer is within lazyRadius_px of it and hops next to the pointer when
the pointer has been farther than that for HOP_AFTER_S (then holds still FREEZE_S), so it
is always near but never runs away from the pointer.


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

import math
from dataclasses import dataclass

MODES = ("left", "double", "right", "drag", "scroll")
DOCK_BUTTONS = ("double", "right", "drag", "scroll")
DOCK_MODES = ("edge", "lazy", "off")
DOCK_EDGES = ("right", "left", "top", "bottom")
DOCK_GAP_PX = 8
HOP_AFTER_S = 0.5
FREEZE_S = 1.0

Rect = tuple[int, int, int, int]  # left, top, right, bottom (right and bottom excluded)


@dataclass(frozen=True)
class Target:
    """A clickable item on screen."""

    left: int
    top: int
    right: int
    bottom: int
    name: str = ""
    kind: str = ""  # UI Automation control type name, or "dock"

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.right - 1) // 2, (self.top + self.bottom - 1) // 2

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def distance(self, x: float, y: float) -> float:
        """Distance from (x, y) to the item's rectangle (0 inside)."""
        dx = max(self.left - x, 0.0, x - (self.right - 1))
        dy = max(self.top - y, 0.0, y - (self.bottom - 1))
        return math.hypot(dx, dy)


def capture(x: float, y: float, targets, radius: float) -> tuple[Target | None, bool]:
    """
    The item a click at (x, y) goes to: (item, inside). Inside an item: the smallest one
    containing the point (inside=True, click where the pointer is). Otherwise the nearest
    within radius (inside=False, click its centre). (None, False) if none.
    """
    inside = [t for t in targets if t.contains(x, y)]
    if inside:
        return min(inside, key=lambda t: t.width * t.height), True
    if radius <= 0:
        return None, False
    best, bestD = None, radius
    for t in targets:
        d = t.distance(x, y)
        if d <= bestD:
            best, bestD = t, d
    return best, False


def stickyGain(x: float, y: float, targets, factor: float, margin: float, maxSize: float) -> float:
    """Speed multiplier at (x, y): factor over an item, back to 1 over margin pixels around it."""
    if factor >= 1:
        return 1.0
    gain = 1.0
    for t in targets:
        if t.width > maxSize or t.height > maxSize:
            continue
        d = t.distance(x, y)
        if d <= 0:
            return factor
        if margin > 0 and d < margin:
            gain = min(gain, factor + (1 - factor) * d / margin)
    return gain


class ClickModes:
    """What the next clench does (see the module docstring)."""

    def __init__(self) -> None:
        self.mode = "left"
        self.holding = False  # drag: the left button is down

    def select(self, mode: str) -> str:
        """A dock button was clenched on. Returns the mode now on."""
        if mode not in DOCK_BUTTONS:
            raise ValueError(f"unknown dock mode {mode!r}")
        if self.holding:  # mid-drag: the next clench drops; the dock is not a drop target
            return self.mode
        self.mode = "left" if self.mode == mode else mode
        return self.mode

    def action(self) -> str:
        """A clench outside the dock: the action to do now ("left", "double", "right", "down", "up", "scrollEnd")."""
        mode = self.mode
        if mode == "left":
            return "left"
        if mode == "drag":
            if not self.holding:
                self.holding = True
                return "down"
            self.holding = False
            self.mode = "left"
            return "up"
        self.mode = "left"
        return "scrollEnd" if mode == "scroll" else mode

    @property
    def scrolling(self) -> bool:
        return self.mode == "scroll"

    def reset(self) -> None:
        self.mode, self.holding = "left", False


def edgeDock(bounds: Rect, edge: str, size: int, gap: int = DOCK_GAP_PX) -> dict[str, Rect]:
    """Dock buttons stacked flush against one edge of bounds, centred along it."""
    left, top, right, bottom = bounds
    n = len(DOCK_BUTTONS)
    span = n * size + (n - 1) * gap
    out = {}
    for i, name in enumerate(DOCK_BUTTONS):
        if edge in ("right", "left"):
            y0 = top + (bottom - top - span) // 2 + i * (size + gap)
            x0 = right - size if edge == "right" else left
        else:
            x0 = left + (right - left - span) // 2 + i * (size + gap)
            y0 = bottom - size if edge == "bottom" else top
        out[name] = (x0, y0, x0 + size, y0 + size)
    return out


def blockDock(origin: tuple[int, int], size: int, gap: int = DOCK_GAP_PX) -> dict[str, Rect]:
    """Dock buttons in a 2x2 block with its top-left corner at origin."""
    x0, y0 = origin
    out = {}
    for i, name in enumerate(DOCK_BUTTONS):
        cx, cy = x0 + (i % 2) * (size + gap), y0 + (i // 2) * (size + gap)
        out[name] = (cx, cy, cx + size, cy + size)
    return out


class LazyDock:
    """
    The 2x2 dock that follows the pointer lazily: it stays put while the pointer is within
    radius of the block's centre, and hops next to the pointer (on the side towards the
    screen's centre) once the pointer has been farther than that for HOP_AFTER_S; after a
    hop it stays put for FREEZE_S.
    """

    def __init__(self, size: int, radius: float, gap: int = DOCK_GAP_PX) -> None:
        self.size, self.radius, self.gap = size, radius, gap
        self.origin: tuple[int, int] | None = None
        self._farSince: float | None = None
        self._frozenUntil = -math.inf
        self.hops = 0

    @property
    def side(self) -> int:
        return 2 * self.size + self.gap

    def _placeNear(self, x: float, y: float, bounds: Rect) -> tuple[int, int]:
        left, top, right, bottom = bounds
        side = self.side
        off = side // 2 + self.size  # clear of the pointer
        cx = x + (off if x < (left + right) / 2 else -off)
        cy = y + (off if y < (top + bottom) / 2 else -off)
        ox = int(min(max(cx - side / 2, left), right - side))
        oy = int(min(max(cy - side / 2, top), bottom - side))
        return ox, oy

    def update(self, x: float, y: float, t: float, bounds: Rect) -> bool:
        """The pointer is at (x, y) at time t (s). True if the dock moved."""
        if self.origin is None:
            self.origin = self._placeNear(x, y, bounds)
            self._frozenUntil = t + FREEZE_S
            return True
        side = self.side
        cx, cy = self.origin[0] + side / 2, self.origin[1] + side / 2
        far = math.hypot(x - cx, y - cy) > self.radius
        if not far:
            self._farSince = None
            return False
        if self._farSince is None:
            self._farSince = t
        if t < self._frozenUntil or t - self._farSince < HOP_AFTER_S:
            return False
        self.origin = self._placeNear(x, y, bounds)
        self._farSince, self._frozenUntil = None, t + FREEZE_S
        self.hops += 1
        return True

    def rects(self) -> dict[str, Rect]:
        return blockDock(self.origin, self.size, self.gap) if self.origin is not None else {}


def dockTargets(rects: dict[str, Rect]) -> list[Target]:
    """The dock's buttons as snap targets."""
    return [Target(*r, name=name, kind="dock") for name, r in rects.items()]
