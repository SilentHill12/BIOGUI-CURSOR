"""
On-screen parts of the system mouse's pointer assistance (pointer_assist.py): the click-type
dock and the ring around the item a click would snap to.

Both are frameless, always-on-top windows that never take the keyboard focus. They are
placed in physical screen pixels (the coordinates of the pointer and UI Automation) through
SetWindowPos, so they line up at any display scaling; Qt then lays out their contents in its
own (scaled) units. The ring lets real mouse clicks through. A decoder click on a dock
button never reaches the dock window: system_mouse.SystemMouse handles it (it is BIOGUI's
own window), but a real mouse click on a button picks that mode too (handy for testing).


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


from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .pointer_assist import DOCK_BUTTONS

LABELS = {"double": "Double", "right": "Right", "drag": "Drag", "scroll": "Scroll"}
ACTIVE_LABELS = {"drag": "Drag\non", "scroll": "Scrolling\n(clench: stop)"}
HOLDING_LABEL = "Drop\n(clench)"
BG, BUTTON, ACTIVE, TEXT, RING = QColor(20, 22, 28, 230), QColor(55, 60, 75), QColor(0, 200, 255), \
    QColor(235, 235, 240), QColor(255, 200, 0)



def toLogical(left: float, top: float, width: float, height: float) -> tuple[int, int, int, int]:
    """
    A rectangle in physical screen pixels -> Qt's device-independent units. Qt keeps each
    screen's top-left corner where it is natively and scales from there by the screen's
    devicePixelRatio, so the screen holding the rectangle's top-left decides.
    """
    from PySide6.QtGui import QGuiApplication

    for screen in QGuiApplication.screens():
        g, dpr = screen.geometry(), screen.devicePixelRatio()
        if g.x() <= left < g.x() + g.width() * dpr and g.y() <= top < g.y() + g.height() * dpr:
            return (round(g.x() + (left - g.x()) / dpr), round(g.y() + (top - g.y()) / dpr),
                    max(1, round(width / dpr)), max(1, round(height / dpr)))
    dpr = QGuiApplication.primaryScreen().devicePixelRatio() if QGuiApplication.primaryScreen() else 1.0
    return round(left / dpr), round(top / dpr), max(1, round(width / dpr)), max(1, round(height / dpr))


def placePhysical(widget: QWidget, left: int, top: int, width: int, height: int) -> None:
    """Put a top-level window at a rectangle in physical screen pixels (always on top, not activated)."""
    widget.setGeometry(*toLogical(left, top, width, height))
    if not widget.isVisible():
        widget.show()


def _floating(widget: QWidget, inputThrough: bool) -> None:
    flags = Qt.FramelessWindowHint | Qt.Tool | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
    if inputThrough:
        flags |= Qt.WindowTransparentForInput
    widget.setWindowFlags(flags)
    widget.setAttribute(Qt.WA_ShowWithoutActivating, True)
    widget.setAttribute(Qt.WA_TranslucentBackground, True)


class DockWindow(QWidget):
    """The click-type buttons. setButtons() places it around them and shows the current mode."""

    modeClicked = Signal(str)  # a real mouse click on a button

    def __init__(self) -> None:
        super().__init__()
        _floating(self, inputThrough=False)
        self._rects: dict[str, tuple[int, int, int, int]] = {}  # physical, relative to the window
        self._origin = (0, 0)
        self._physSize = (1, 1)
        self._mode, self._holding = "left", False
        self._placed = None

    def setButtons(self, rects: dict[str, tuple[int, int, int, int]], mode: str, holding: bool) -> None:
        if not rects:
            self.hide()
            return
        left = min(r[0] for r in rects.values())
        top = min(r[1] for r in rects.values())
        right = max(r[2] for r in rects.values())
        bottom = max(r[3] for r in rects.values())
        place = (left, top, right - left, bottom - top)
        self._rects = {k: (r[0] - left, r[1] - top, r[2] - left, r[3] - top) for k, r in rects.items()}
        self._physSize = (place[2], place[3])
        if place != self._placed or not self.isVisible():
            placePhysical(self, *place)
            self._placed = place
        if (mode, holding) != (self._mode, self._holding):
            self._mode, self._holding = mode, holding
            self.update()

    def _scaled(self, r) -> QRectF:
        sx, sy = self.width() / self._physSize[0], self.height() / self._physSize[1]
        return QRectF(r[0] * sx, r[1] * sy, (r[2] - r[0]) * sx, (r[3] - r[1]) * sy)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        font = QFont(self.font())
        font.setPointSizeF(max(8.0, font.pointSizeF()))
        font.setBold(True)
        p.setFont(font)
        for name in DOCK_BUTTONS:
            if name not in self._rects:
                continue
            box = self._scaled(self._rects[name]).adjusted(1, 1, -1, -1)
            on = self._mode == name
            p.setPen(Qt.NoPen)
            p.setBrush(ACTIVE if on else BUTTON)
            p.drawRoundedRect(box, 8, 8)
            p.setPen(QColor(10, 10, 10) if on else TEXT)
            label = HOLDING_LABEL if (name == "drag" and self._holding) else (ACTIVE_LABELS.get(name) if on else None)
            p.drawText(box, Qt.AlignCenter | Qt.TextWordWrap, label or LABELS[name])
        p.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        for name in DOCK_BUTTONS:
            if name in self._rects and self._scaled(self._rects[name]).contains(pos):
                self.modeClicked.emit(name)
                return


class RingWindow(QWidget):
    """A frame around the item a click would go to now; real clicks pass through it."""

    PAD = 6  # physical pixels around the item

    def __init__(self) -> None:
        super().__init__()
        _floating(self, inputThrough=True)
        self._shown = None

    def showAround(self, rect: tuple[int, int, int, int] | None) -> None:
        if rect is None:
            if self.isVisible():
                self.hide()
            self._shown = None
            return
        l, t, r, b = rect
        place = (l - self.PAD, t - self.PAD, r - l + 2 * self.PAD, b - t + 2 * self.PAD)
        if place != self._shown or not self.isVisible():
            placePhysical(self, *place)
            self._shown = place

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(RING, 3))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 6, 6)
        p.end()
