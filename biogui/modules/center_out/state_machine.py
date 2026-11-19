"""
Timeline of the center-out task: given the time since the task started, which
segment (start screen, trial phase, rest) it is, and where the cursor is planned
to be.

Timeline: START screen, then for each trial its phases, with a rest between
consecutive trials (none after the last one). Segments are half-open intervals
[start, end): at exactly a boundary, the new segment has begun. Boundaries are
kept in integer milliseconds so they are exact.

The clench phase, if the config has one, runs between the target hold and the return.
It is number 7 although it comes fifth, so that phases 5 and 6 mean the same in every
session. An idle trial (target IDLE_TARGET) has the same phases and timing as a reach,
without the clench, and the cursor stays at the centre.

To add a mid-session break later: in _buildTimeline, append a segment of a new
kind (e.g. "break") between trials, give it a trigger code in _triggerFor, and
draw it in the widget. Nothing else depends on the timeline being only
start/trial/rest.

Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from .config import CLENCH_KEY, PHASE_KEYS
from .schedule import IDLE_TARGET, TrialSchedule, targetPosition

# Phase numbers (1-based, as in the trigger code)
HOLD_CENTER, CUE, MOVE_OUT, HOLD_TARGET, MOVE_BACK, HOLD_END, CLENCH = range(1, 8)
PHASE_NAMES = dict(zip(range(1, 8), PHASE_KEYS + (CLENCH_KEY,)))
PHASE_ORDER = (HOLD_CENTER, CUE, MOVE_OUT, HOLD_TARGET, CLENCH, MOVE_BACK, HOLD_END)

# Phases in which the active target is drawn filled, or an idle trial says so
LIT_PHASES = (CUE, MOVE_OUT, HOLD_TARGET, CLENCH, MOVE_BACK)

START_TRIGGER = 0
REST_TRIGGER = -999


def minimumJerk(start: float, end: float, s: float) -> float:
    """Minimum-jerk interpolation, s in [0, 1] (clamped)."""
    s = min(max(s, 0.0), 1.0)
    return start + (end - start) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def trialTrigger(trial: int, target: int, phase: int) -> int:
    """Trigger code during a trial: trial*100 + target*10 + phase."""
    return trial * 100 + target * 10 + phase


@dataclass(frozen=True)
class Segment:
    """One piece of the timeline. trial/target/phase are 0 outside trials."""

    index: int
    kind: str  # "start", "trial", "rest"
    start_ms: int
    duration_ms: int
    trial: int = 0
    target: int = 0
    phase: int = 0
    trigger: int = 0

    @property
    def end_ms(self) -> int:
        return self.start_ms + self.duration_ms


@dataclass(frozen=True)
class TaskState:
    """
    State of the task at one instant.

    kind is "start", "trial", "rest" or "done". target_x/y is the current trial's
    target (also in phases 1 and 6, when it is not drawn) and None outside trials and
    in idle trials. planned_x/y is where the scripted path puts the cursor.
    """

    segment: Segment | None
    kind: str
    trial: int
    target: int
    phase: int
    trigger: int
    targetLit: bool
    target_x: float | None
    target_y: float | None
    planned_x: float
    planned_y: float
    # Closed loop only (closed_loop.py)
    recenter: bool = False  # put the cursor back at the centre on this frame
    cursorLive: bool = True  # the decoder moves the cursor
    outcome: str = ""  # set on the frame a trial ends
    hits: int | None = None  # targets reached and held; None in open loop
    returns: int | None = None  # of those, back to the centre and held; None in open loop


class TaskStateMachine:
    """
    Center-out task timeline built from a validated config and a schedule.

    Parameters
    ----------
    config : dict
        Validated config (see config.py).
    schedule : TrialSchedule
        Target order.
    """

    closedLoop = False

    def __init__(self, config: dict, schedule: TrialSchedule) -> None:
        self.config = config
        self.schedule = schedule
        self.nTargets = config["nTargets"]
        self.radius = config["radius"]
        self.targetPositions = {
            k: targetPosition(k, self.nTargets, self.radius)
            for k in range(1, self.nTargets + 1)
        }
        self.segments = self._buildTimeline()
        self._starts = [seg.start_ms for seg in self.segments]
        self.duration_ms = self.segments[-1].end_ms

    def _triggerFor(self, kind: str, trial: int = 0, target: int = 0, phase: int = 0) -> int:
        if kind == "trial":
            return trialTrigger(trial, target, phase)
        if kind == "rest":
            return REST_TRIGGER
        return START_TRIGGER

    def _buildTimeline(self) -> list[Segment]:
        phases_ms = self.config["phases_ms"]
        segments: list[Segment] = []
        t = 0

        def add(kind: str, duration: int, trial=0, target=0, phase=0) -> None:
            nonlocal t
            if duration <= 0:
                return
            segments.append(
                Segment(
                    index=len(segments),
                    kind=kind,
                    start_ms=t,
                    duration_ms=duration,
                    trial=trial,
                    target=target,
                    phase=phase,
                    trigger=self._triggerFor(kind, trial, target, phase),
                )
            )
            t += duration

        add("start", self.config["start_ms"])
        nTrials = len(self.schedule)
        for trialIdx in range(nTrials):
            trial, target = trialIdx + 1, self.schedule[trialIdx]
            for phase in PHASE_ORDER:
                if phase == CLENCH and target == IDLE_TARGET:
                    continue
                add("trial", phases_ms.get(PHASE_NAMES[phase], 0), trial, target, phase)
            if trial < nTrials:
                add("rest", self.config["rest_ms"])
        return segments

    @property
    def duration_s(self) -> float:
        return self.duration_ms / 1000

    def segmentAt(self, t: float) -> Segment | None:
        """Segment at time t (seconds since task start); None before 0 or when done."""
        t_ms = t * 1000
        if t_ms < 0 or t_ms >= self.duration_ms:
            return None
        return self.segments[bisect.bisect_right(self._starts, t_ms) - 1]

    def stateAt(self, t: float) -> TaskState:
        """Full task state at time t (seconds since task start)."""
        seg = self.segmentAt(t)
        if seg is None:
            kind = "done" if t * 1000 >= self.duration_ms else "start"
            return TaskState(seg, kind, 0, 0, 0, START_TRIGGER, False, None, None, 0.0, 0.0)

        if seg.kind != "trial":
            return TaskState(seg, seg.kind, 0, 0, 0, seg.trigger, False, None, None, 0.0, 0.0)

        if seg.target == IDLE_TARGET:
            return TaskState(seg, "trial", seg.trial, seg.target, seg.phase, seg.trigger, False, None, None, 0.0, 0.0)

        tx, ty = self.targetPositions[seg.target]
        s = (t * 1000 - seg.start_ms) / seg.duration_ms
        if seg.phase == MOVE_OUT:
            px, py = minimumJerk(0.0, tx, s), minimumJerk(0.0, ty, s)
        elif seg.phase in (HOLD_TARGET, CLENCH):
            px, py = tx, ty
        elif seg.phase == MOVE_BACK:
            px, py = minimumJerk(tx, 0.0, s), minimumJerk(ty, 0.0, s)
        else:
            px, py = 0.0, 0.0

        return TaskState(
            seg,
            "trial",
            seg.trial,
            seg.target,
            seg.phase,
            seg.trigger,
            seg.phase in LIT_PHASES,
            tx,
            ty,
            px,
            py,
        )
