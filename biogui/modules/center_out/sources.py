"""
Cursor sources: what moves the cursor on screen.

Open loop uses ScriptedSource (the cursor follows the planned path). Closing the
loop means writing DecodedSource and selecting it with "source": "decoded" in
the config; the task, widget and log do not change.

Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

from abc import ABC, abstractmethod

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
    Closed loop (not built yet): the cursor is the decoder's output.

    Plan: subscribe to BIOGUI's processed EMG (MainController.signalsReady or the
    processing module), run the fitted decoder (e.g. a Kalman filter) on each
    packet, and return the latest decoded (x, y) from position(t), clipped to the
    workspace. Position mode returns the decoded map position; velocity mode
    integrates the decoded velocity, with a dead zone near the centre. Hit/miss,
    hold tolerance and reach timeout ("holdTolerance", "reachTimeout_ms" in the
    config, "outcome" in the log) are decided by the task once this exists.
    """

    name = "decoded"

    def position(self, t: float) -> tuple[float, float]:
        raise NotImplementedError("DecodedSource is not built yet.")


def makeSource(config: dict, stateMachine: TaskStateMachine) -> CursorSource:
    """Build the cursor source named in config["source"]."""
    if config["source"] == "scripted":
        return ScriptedSource(stateMachine)
    raise ValueError(f"Unknown or unbuilt cursor source: {config['source']!r}")
