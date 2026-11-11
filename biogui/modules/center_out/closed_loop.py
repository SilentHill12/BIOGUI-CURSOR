"""
Closed-loop center-out task: the cursor, not the clock, ends the movement phases.

Same six phases and trigger codes as the open-loop task (state_machine.py):
  1 holdCenter  fixed time, cursor frozen at the centre
  2 cue         fixed time, target lit, cursor frozen
  3 moveOut     until the cursor is within holdTolerance of the target, or the reach times out
  4 holdTarget  stay within tolerance for the hold time; leaving goes back to phase 3
  7 clench      only if the config has phases_ms.clench: fixed time, CLENCH cued, cursor
                frozen on the target (as in open loop), then the return
  5 moveBack    until the cursor is within holdTolerance of the centre, or the return times out
  6 holdEnd     stay at the centre for the hold time; leaving goes back to phase 5
reachTimeout_ms applies from the first entry into phase 3 and, separately, phase 5.

Outcomes, one per trial: "hit" (reach, hold, return and final hold done),
"timeout_reach", or "timeout_return". After a trial, the cursor recentres for the rest.
Two counts are kept apart: `hits`, trials whose target was reached and held (phase 4
completed, so "timeout_return" counts), and `returns`, trials that also came back to
the centre and held it (outcome "hit").

update() builds the timeline as it happens: `segments` grows, and each segment's start
and duration are the actual ones, which the session file records like the open-loop
ones. `results` holds one entry per finished trial.

Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import math
from dataclasses import replace

from .schedule import TrialSchedule, targetPosition
from .config import CLENCH_KEY
from .state_machine import (
    CLENCH,
    CUE,
    HOLD_CENTER,
    HOLD_END,
    HOLD_TARGET,
    LIT_PHASES,
    MOVE_BACK,
    MOVE_OUT,
    REST_TRIGGER,
    START_TRIGGER,
    Segment,
    TaskState,
    trialTrigger,
)

LIVE_PHASES = (MOVE_OUT, HOLD_TARGET, MOVE_BACK, HOLD_END)


class ClosedLoopStateMachine:
    """
    Parameters
    ----------
    config : dict
        Validated config with "holdTolerance" and "reachTimeout_ms".
    schedule : TrialSchedule
        Target order.
    """

    closedLoop = True

    def __init__(self, config: dict, schedule: TrialSchedule) -> None:
        self.config = config
        self.schedule = schedule
        self.nTargets = config["nTargets"]
        self.radius = config["radius"]
        self.targetPositions = {
            k: targetPosition(k, self.nTargets, self.radius) for k in range(1, self.nTargets + 1)
        }
        self._phases = config["phases_ms"]
        self._tolerance = config["holdTolerance"]
        self._timeout = config["reachTimeout_ms"]

        self.segments: list[Segment] = []
        self.results: list[dict] = []
        self.hits = 0  # target reached and held
        self.returns = 0  # and back to the centre and held

        self._kind = None
        self._trialIdx = -1
        self._phase = 0
        self._phaseStart = 0.0
        self._reachStart = 0.0
        self._returnStart = 0.0
        self._reachTime = None
        self._returnTime = None
        self._recenter = False

    # ---------- For the session file ----------

    @property
    def duration_ms(self) -> int:
        """Time from the start to the end of the latest segment so far."""
        return self.segments[-1].end_ms if self.segments else 0

    @property
    def duration_s(self) -> float:
        return self.duration_ms / 1000

    # ---------- Timeline ----------

    def _enter(self, kind: str, t_ms: float, phase: int = 0) -> None:
        start = int(round(t_ms))
        if self.segments:
            last = self.segments[-1]
            self.segments[-1] = replace(last, duration_ms=start - last.start_ms)
        trial = target = 0
        if kind == "trial":
            trial, target = self._trialIdx + 1, self.schedule[self._trialIdx]
            trigger = trialTrigger(trial, target, phase)
        else:
            trigger = REST_TRIGGER if kind == "rest" else START_TRIGGER
        self.segments.append(Segment(len(self.segments), kind, start, 0, trial, target, phase, trigger))
        self._kind, self._phase, self._phaseStart = kind, phase, t_ms

    def _beginTrial(self, t_ms: float) -> None:
        self._trialIdx += 1
        self._reachTime = None
        self._returnTime = None
        self._recenter = True
        self._enter("trial", t_ms, HOLD_CENTER)

    def _endTrial(self, t_ms: float, outcome: str) -> None:
        self.returns += outcome == "hit"
        self.results.append({
            "trial": self._trialIdx + 1,
            "target": self.schedule[self._trialIdx],
            "outcome": outcome,
            "target_hit": outcome != "timeout_reach",
            "returned": outcome == "hit",
            "reach_ms": self._reachTime,
            "return_ms": self._returnTime,
            "end_ms": int(round(t_ms)),
        })
        self._recenter = True
        if self._trialIdx + 1 >= len(self.schedule):
            self._enter("done", t_ms)
        elif self.config["rest_ms"] > 0:
            self._enter("rest", t_ms)
        else:
            self._beginTrial(t_ms)

    def _step(self, t_ms: float, cursor: tuple[float, float]) -> str:
        """Advance the task; returns the outcome if a trial ended on this frame."""
        elapsed = t_ms - self._phaseStart
        if self._kind == "start":
            if elapsed >= self.config["start_ms"]:
                self._beginTrial(t_ms)
        elif self._kind == "rest":
            if elapsed >= self.config["rest_ms"]:
                self._beginTrial(t_ms)
        elif self._kind == "trial":
            tx, ty = self.targetPositions[self.schedule[self._trialIdx]]
            onTarget = math.hypot(cursor[0] - tx, cursor[1] - ty) <= self._tolerance
            onCenter = math.hypot(cursor[0], cursor[1]) <= self._tolerance
            phase = self._phase
            if phase == HOLD_CENTER and elapsed >= self._phases["holdCenter"]:
                self._enter("trial", t_ms, CUE)
            elif phase == CUE and elapsed >= self._phases["cue"]:
                self._reachStart = t_ms
                self._enter("trial", t_ms, MOVE_OUT)
            elif phase == MOVE_OUT:
                if onTarget:
                    if self._reachTime is None:
                        self._reachTime = int(round(t_ms - self._reachStart))
                    self._enter("trial", t_ms, HOLD_TARGET)
                elif t_ms - self._reachStart >= self._timeout:
                    self._endTrial(t_ms, "timeout_reach")
                    return "timeout_reach"
            elif phase == HOLD_TARGET:
                if not onTarget:
                    self._enter("trial", t_ms, MOVE_OUT)
                elif elapsed >= self._phases["holdTarget"]:
                    self.hits += 1
                    if CLENCH_KEY in self._phases:
                        self._enter("trial", t_ms, CLENCH)
                    else:
                        self._returnStart = t_ms
                        self._enter("trial", t_ms, MOVE_BACK)
            elif phase == CLENCH:
                if elapsed >= self._phases[CLENCH_KEY]:
                    self._returnStart = t_ms
                    self._enter("trial", t_ms, MOVE_BACK)
            elif phase == MOVE_BACK:
                if onCenter:
                    if self._returnTime is None:
                        self._returnTime = int(round(t_ms - self._returnStart))
                    self._enter("trial", t_ms, HOLD_END)
                elif t_ms - self._returnStart >= self._timeout:
                    self._endTrial(t_ms, "timeout_return")
                    return "timeout_return"
            elif phase == HOLD_END:
                if not onCenter:
                    self._enter("trial", t_ms, MOVE_BACK)
                elif elapsed >= self._phases["holdEnd"]:
                    self._endTrial(t_ms, "hit")
                    return "hit"
        return ""

    def update(self, t: float, cursor: tuple[float, float]) -> TaskState:
        """Advance to time t (seconds since task start) given where the cursor is now."""
        t_ms = t * 1000
        self._recenter = False
        if self._kind is None:
            self._enter("start", 0.0)
        outcome = self._step(t_ms, cursor) if self._kind != "done" else ""

        recenter = self._recenter
        if self._kind == "done":
            return TaskState(None, "done", 0, 0, 0, START_TRIGGER, False, None, None, 0.0, 0.0,
                             recenter=recenter, cursorLive=False, outcome=outcome, hits=self.hits, returns=self.returns)
        seg = self.segments[-1]
        if self._kind != "trial":
            return TaskState(seg, self._kind, 0, 0, 0, seg.trigger, False, None, None, 0.0, 0.0,
                             recenter=recenter, cursorLive=False, outcome=outcome, hits=self.hits, returns=self.returns)
        tx, ty = self.targetPositions[seg.target]
        reaching = seg.phase in (MOVE_OUT, HOLD_TARGET, CLENCH)
        return TaskState(
            seg, "trial", seg.trial, seg.target, seg.phase, seg.trigger, seg.phase in LIT_PHASES, tx, ty,
            tx if reaching else 0.0, ty if reaching else 0.0,
            recenter=recenter, cursorLive=seg.phase in LIVE_PHASES, outcome=outcome, hits=self.hits, returns=self.returns,
        )
