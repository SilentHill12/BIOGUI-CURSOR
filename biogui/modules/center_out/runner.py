"""
Frame loop of the center-out task, without Qt.

Each tick reads the clock, asks the state machine for the segment, sets the
trigger when the segment changes, asks the cursor source for the cursor, and logs
the frame. The controller calls tick() from a ~60 Hz QTimer; tests call it with a
fake clock.

The task clock runs from start() and is only sampled by ticks, so a late frame
never shifts later phases. A trigger is set on the first frame of its segment,
i.e. at most one frame late; the session file holds the exact planned and
observed starts.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import time
from typing import Callable

from .session_log import SessionLogger
from .sources import CursorSource
from .state_machine import START_TRIGGER, TaskState, TaskStateMachine


class TaskRunner:
    """
    Parameters
    ----------
    stateMachine : TaskStateMachine
        Task timeline.
    source : CursorSource
        Moves the cursor.
    setTrigger : callable
        Called with the new trigger value at the start of every segment, and with
        0 once the task is over.
    logger : SessionLogger or None
        Sidecar writer.
    clock, wallClock : callable
        Monotonic clock (s) and Unix clock (s); time.perf_counter / time.time.
    """

    def __init__(
        self,
        stateMachine: TaskStateMachine,
        source: CursorSource,
        setTrigger: Callable[[int], None],
        logger: SessionLogger | None = None,
        clock: Callable[[], float] = time.perf_counter,
        wallClock: Callable[[], float] = time.time,
    ) -> None:
        self._sm = stateMachine
        self._source = source
        self._setTrigger = setTrigger
        self._logger = logger
        self._clock = clock
        self._wallClock = wallClock

        self._perf0: float | None = None
        self._lastSegment: int | None = None
        self._done = False
        self._stopped = False

    @property
    def done(self) -> bool:
        """True once the last segment has ended."""
        return self._done

    @property
    def running(self) -> bool:
        return self._perf0 is not None and not self._stopped

    def start(self) -> None:
        """Set the task's time zero and open the log."""
        self._perf0 = self._clock()
        wall0_ms = self._wallClock() * 1000
        self._source.start()
        if self._logger is not None:
            self._logger.begin(self._perf0, wall0_ms)

    def tick(self) -> tuple[TaskState, tuple[float, float]]:
        """Advance one frame; returns the state and cursor to draw."""
        perf = self._clock()
        wall_ms = self._wallClock() * 1000
        t = perf - self._perf0
        if self._sm.closedLoop:
            state = self._sm.update(t, self._source.position(t))
            if state.recenter:
                self._source.recenter()
            self._source.setLive(state.cursorLive)
        else:
            state = self._sm.stateAt(t)

        if state.kind == "done":
            if not self._done:
                self._done = True
                self._setTrigger(START_TRIGGER)
                if state.outcome and self._logger is not None:  # the last trial's outcome
                    self._logger.logFrame(perf, wall_ms, state, self._source.position(t), self._source.name,
                                          getattr(self._source, "decoded", None))
            return state, (0.0, 0.0)

        if state.segment.index != self._lastSegment:
            self._lastSegment = state.segment.index
            self._setTrigger(state.trigger)
            if self._logger is not None:
                self._logger.segmentStarted(state.segment, perf, wall_ms)

        cursor = self._source.position(t)
        if self._logger is not None:
            self._logger.logFrame(perf, wall_ms, state, cursor, self._source.name,
                                  getattr(self._source, "decoded", None))
        return state, cursor

    def stop(self, reason: str) -> None:
        """Stop the source and close the log; reason is stored in the session file."""
        if self._stopped or self._perf0 is None:
            return
        self._stopped = True
        self._source.stop()
        if self._logger is not None:
            self._logger.close(reason)
