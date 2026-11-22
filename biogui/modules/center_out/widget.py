"""
Display of the center-out task. Drawing only: the controller tells it what to
show each frame.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QCloseEvent, QColor, QFont, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .schedule import IDLE_TARGET
from .state_machine import CLENCH, LIT_PHASES, TaskState

# Fraction of the shorter window side used by the square workspace
AREA_FRACTION = 0.9

BACKGROUND = QColor("#0b0b0e")
OUTLINE = QColor(120, 120, 130, 110)
OUTLINE_REST = QColor(70, 70, 78, 70)
CENTER = QColor(150, 150, 160)
CENTER_REST = QColor(80, 80, 88)
TARGET_LIT = QColor("#f5a623")
TARGET_CLENCH = QColor("#ff2d9b")
CURSOR =QColor("#00d5ff")
CURSOR_REST = QColor("#2a5560")
TEXT = QColor(230, 230, 235)
TEXT_DIM = QColor(130, 130, 140)
CLICK = QColor(255, 255, 255)
CLICK_FLASH_S = 0.35  # how long a click's flash stays on screen


def worldToScreen(x: float, y: float, cx: float, cy: float, half: float) -> tuple[float, float]:
    """
    Map workspace (x, y), y up, to widget pixels, y down.

    (cx, cy) is the pixel position of the workspace centre and half the pixel
    length of one workspace unit.
    """
    return cx + x * half, cy - y * half


class CenterOutWidget(QWidget):
    """
    Full-screen task display.

    Parameters
    ----------
    config : dict
        Validated config (sizes, instruction, number of trials).
    targetPositions : dict of int: (float, float)
        Target positions in workspace units.
    """

    widgetClosed = Signal()
    tuneRequested = Signal(str, int)  # live tuning key: setting name, +1 / -1
    escapePressed = Signal()  # system-mouse mode only (escapeCloses False): Esc goes to the controller
    mouseToggleRequested = Signal()  # M key: system mouse on / off

    def __init__(self, config: dict, targetPositions: dict) -> None:
        super().__init__()
        self.setWindowTitle("Center-out task")
        self.resize(900, 900)
        self.setAttribute(Qt.WA_OpaquePaintEvent)

        self._config = config
        self._targetPositions = targetPositions
        self._nTrials = config["nTrials"]
        self._state: TaskState | None = None
        self._cursor = (0.0, 0.0)
        self._lastTrial = 0
        self._status = ""
        self._mouseStatus = ""  # system mouse on / off, top left
        self.escapeCloses = True  # False in system-mouse mode: the controller decides (escapePressed)
        # Clench decoders only: None until the controller reports a clench state
        self._clicks: int | None = None
        self._clenchEngaged = False
        self._flashUntil = 0.0

    # ---------- Geometry ----------

    def area(self) -> tuple[float, float, float]:
        """(cx, cy, half): workspace centre in pixels and pixels per workspace unit."""
        side = AREA_FRACTION * min(self.width(), self.height())
        return self.width() / 2, self.height() / 2, side / 2

    def toScreen(self, x: float, y: float) -> QPointF:
        return QPointF(*worldToScreen(x, y, *self.area()))

    # ---------- Updates from the controller ----------

    def setFrame(self, state: TaskState, cursor: tuple[float, float]) -> None:
        self._state = state
        self._cursor = cursor
        if state.trial:
            self._lastTrial = state.trial
        self.update()

    def setClench(self, engaged: bool, clicks: int, click: bool) -> None:
        """Clench decoder: cursor frozen for a clench, clicks so far, and whether one just fired (flash)."""
        self._clenchEngaged = engaged
        self._clicks = clicks
        if click:
            self._flashUntil = time.monotonic() + CLICK_FLASH_S
        self.update()

    def setStatus(self, text: str) -> None:
        """A short warning shown in a corner (e.g. no EMG arriving)."""
        self._status = text
        self.update()

    def setMouseStatus(self, text: str) -> None:
        """System-mouse mode: whether the decoder drives the pointer (top left)."""
        if text != self._mouseStatus:
            self._mouseStatus = text
            self.update()

    # ---------- Drawing ----------

    def _circle(self, p: QPainter, x: float, y: float, r: float) -> None:
        _, _, half = self.area()
        p.drawEllipse(self.toScreen(x, y), r * half, r * half)

    def _text(self, p: QPainter, rect: QRectF, text: str, size: int, color: QColor, flags) -> None:
        p.setPen(color)
        p.setFont(QFont("Arial", size))
        p.drawText(rect, flags, text)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), BACKGROUND)

        state = self._state
        kind = state.kind if state is not None else "start"
        dim = kind != "trial"
        _, cy, half = self.area()
        targetR = self._config["targetSize"]
        cursorR = self._config["cursorSize"]

        # Target outlines, shown faintly during trials and rests (not behind the
        # START / DONE text)
        p.setBrush(Qt.NoBrush)
        if kind in ("trial", "rest"):
            p.setPen(QPen(OUTLINE_REST if dim else OUTLINE, 2))
            for x, y in self._targetPositions.values():
                self._circle(p, x, y, targetR)

        # Active target, filled during cue / move out / hold / clench / move back. The
        # clench cue changes the target, where the subject is looking, and adds a word.
        clench = state is not None and state.phase == CLENCH
        if state is not None and state.targetLit:
            p.setPen(Qt.NoPen)
            p.setBrush(TARGET_CLENCH if clench else TARGET_LIT)
            self._circle(p, state.target_x, state.target_y, targetR)
            if clench:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(TARGET_CLENCH, 5))
                self._circle(p, state.target_x, state.target_y, targetR * 1.6)

        # Centre marker (center-out only: random pursuit has no fixed targets and no return)
        if self._targetPositions:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(CENTER_REST if dim else CENTER, 2))
            self._circle(p, 0.0, 0.0, cursorR * 1.6)

        full = QRectF(self.rect())
        if kind == "start":
            self._text(p, full.adjusted(0, 0, 0, -0.5 * half), "START", 40, TEXT, Qt.AlignCenter)
            instruction = self._config.get("instruction", "")
            if instruction:
                rect = QRectF(0, cy + 0.25 * half, self.width(), 0.3 * half)
                self._text(p, rect, instruction, 20, TEXT_DIM, Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap)
        elif kind == "done":
            self._text(p, full.adjusted(0, 0, 0, -0.5 * half), "DONE", 40, TEXT, Qt.AlignCenter)
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(CURSOR_REST if kind == "rest" else CURSOR)
            self._circle(p, self._cursor[0], self._cursor[1], cursorR)
            # Clench decoder: a thin ring while the cursor is frozen for a clench, a wide
            # bright one (and the window's edge) for a moment after a click
            if time.monotonic() < self._flashUntil:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(CLICK, 6))
                self._circle(p, self._cursor[0], self._cursor[1], cursorR * 2.4)
                p.setPen(QPen(CLICK, 8))
                p.drawRect(QRectF(self.rect()).adjusted(4, 4, -4, -4))
            elif self._clenchEngaged:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(CLICK, 2))
                self._circle(p, self._cursor[0], self._cursor[1], cursorR * 1.5)
            if kind == "rest":
                rect = QRectF(0, cy + 0.2 * half, self.width(), 0.15 * half)
                self._text(p, rect, "rest", 18, TEXT_DIM, Qt.AlignHCenter | Qt.AlignTop)
            elif clench:
                rect = QRectF(0, cy + 0.15 * half, self.width(), 0.3 * half)
                self._text(p, rect, "CLENCH", 40, TARGET_CLENCH, Qt.AlignHCenter | Qt.AlignTop)
            elif state.target == IDLE_TARGET and state.phase in LIT_PHASES:
                rect = QRectF(0, cy + 0.15 * half, self.width(), 0.3 * half)
                self._text(p, rect, "IDLE", 40, TEXT, Qt.AlignHCenter | Qt.AlignTop)

        # Trial counter, with target hits and returns in closed loop
        rect = QRectF(self.rect()).adjusted(16, 16, -16, -16)
        counter = f"{self._lastTrial} / {self._nTrials}"
        if state is not None and state.hits is not None:
            counter += f"   hits {state.hits}"
            if state.returns is not None:
                counter += f"   returns {state.returns}"
        if self._clicks is not None:
            counter += f"   clicks {self._clicks}"
        self._text(p, rect, counter, 12, TEXT_DIM, Qt.AlignRight | Qt.AlignBottom)
        if self._status:
            self._text(p, rect, self._status, 12, TEXT, Qt.AlignLeft | Qt.AlignBottom)
        if self._mouseStatus:
            self._text(p, rect, self._mouseStatus, 12, TEXT, Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap)
        p.end()

    # ---------- Window ----------

    # Live tuning keys (closed loop): (setting, step direction)
    TUNING_KEYS = {Qt.Key_Up: ("gain", 1), Qt.Key_Down: ("gain", -1),
                   Qt.Key_BracketRight: ("kalmanTau_s", 1), Qt.Key_BracketLeft: ("kalmanTau_s", -1),
                   Qt.Key_PageUp: ("kalmanProcessScale", 1), Qt.Key_PageDown: ("kalmanProcessScale", -1)}

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Escape:
            if self.escapeCloses:
                self.close()
            else:
                self.escapePressed.emit()
        elif event.key() == Qt.Key_M:
            self.mouseToggleRequested.emit()
        elif event.key() in self.TUNING_KEYS:
            self.tuneRequested.emit(*self.TUNING_KEYS[event.key()])
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.widgetClosed.emit()
        event.accept()
