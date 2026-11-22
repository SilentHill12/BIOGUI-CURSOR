"""
Cursor sources: what moves the cursor on screen.

Open loop uses ScriptedSource (the cursor follows the planned path). Closed loop
uses DecodedSource ("source": "decoded" in the config).

Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque

from .state_machine import TaskStateMachine


class CursorSource(ABC):
    """
    Interface of a cursor source.

    position(t) returns the cursor position (x, y) in workspace units, y up, at t
    seconds since the task started. start() and stop() bracket a session.
    """

    name: str = ""

    def start(self) -> None:
        """Called once when the task starts."""

    def stop(self) -> None:
        """Called once when the task stops."""

    @abstractmethod
    def position(self, t: float) -> tuple[float, float]: ...


class ScriptedSource(CursorSource):
    """Open loop: the cursor is the state machine's planned position."""

    name = "scripted"

    def __init__(self, stateMachine: TaskStateMachine) -> None:
        self._stateMachine = stateMachine

    def position(self, t: float) -> tuple[float, float]:
        state = self._stateMachine.stateAt(t)
        return state.planned_x, state.planned_y


class DecodedSource(CursorSource):
    """
    Closed loop, velocity mode: the decoder's velocity moves the cursor.

    setVelocity() takes each new decoded velocity (about 20 per second); position(t)
    integrates the latest one up to t (about 60 times per second), so the cursor moves
    smoothly between updates. Applied in this order:
    - smoothing: causal moving average over the last `smoothing` velocities;
    - dead zone: speeds below deadZone count as zero, and only the speed above it moves
      the cursor, so there is no jump at the edge of the zone;
    - gain: multiplies the velocity;
    - the cursor is clamped to the workspace [-1, 1] x [-1, 1].
    The cursor only moves while live (see ClosedLoopStateMachine) and not frozen
    (setFrozen: while a jaw clench is detected, see click.py).
    """

    name = "decoded"

    def __init__(self, gain: float = 1.0, deadZone: float = 0.0, smoothing: int = 1) -> None:
        self._gain = gain
        self._deadZone = deadZone
        self._recent: deque = deque(maxlen=smoothing)
        self._x, self._y = 0.0, 0.0
        self._vx, self._vy = 0.0, 0.0  # after smoothing, dead zone and gain
        self._tLast: float | None = None
        self.live = False
        self.frozen = False
        self.decoded = (0.0, 0.0)  # latest decoder output, as it came

    def setVelocity(self, vx: float, vy: float) -> None:
        self.decoded = (vx, vy)
        self._recent.append((vx, vy))
        mx = sum(v[0] for v in self._recent) / len(self._recent)
        my = sum(v[1] for v in self._recent) / len(self._recent)
        speed = math.hypot(mx, my)
        keep = max(speed - self._deadZone, 0.0) / speed if speed > 0 else 0.0
        self._vx, self._vy = self._gain * keep * mx, self._gain * keep * my

    @property
    def velocity(self) -> tuple[float, float]:
        """The velocity that moves the cursor (after smoothing, dead zone and gain), workspace units / s."""
        return self._vx, self._vy

    @property
    def gain(self) -> float:
        return self._gain

    def setGain(self, gain: float) -> None:
        """Change the gain while running (applies from the next decoded velocity)."""
        self._gain = float(gain)

    def setLive(self, live: bool) -> None:
        self.live = live

    def setFrozen(self, frozen: bool) -> None:
        """Hold the cursor still (a clench is under way) without changing what the task allows."""
        self.frozen = frozen

    def recenter(self) -> None:
        self._x, self._y = 0.0, 0.0
        self._recent.clear()
        self._vx, self._vy = 0.0, 0.0

    def position(self, t: float) -> tuple[float, float]:
        if self._tLast is not None and self.live and not self.frozen and t > self._tLast:
            dt = t - self._tLast
            self._x = min(max(self._x + self._vx * dt, -1.0), 1.0)
            self._y = min(max(self._y + self._vy * dt, -1.0), 1.0)
        if self._tLast is None or t > self._tLast:
            self._tLast = t
        return self._x, self._y


def makeSource(config: dict, stateMachine: TaskStateMachine) -> CursorSource:
    """Build the cursor source named in config["source"]."""
    if config["source"] == "scripted":
        return ScriptedSource(stateMachine)
    if config["source"] == "decoded":
        d = config["decoder"]
        return DecodedSource(d["gain"], d["deadZone"], d["smoothing"])
    raise ValueError(f"Unknown or unbuilt cursor source: {config['source']!r}")
