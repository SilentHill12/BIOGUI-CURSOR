"""
Random pursuit (closed loop only): one target at a time, at a random spot, reached
straight from wherever the cursor is; there is no return to the centre.

Each trial:
  3 moveOut     the target appears; until the cursor is within holdTolerance of it, or the
                reach times out (reachTimeout_ms, from the target's appearance)
  4 holdTarget  stay within tolerance for phases_ms.holdTarget; leaving goes back to phase 3
  7 clench      CLENCH cued, cursor frozen on the target, until the decoder's click fires,
                or phases_ms.clench passes without one
Then the next target appears (after rest_ms, if any). Clicks before the CLENCH cue do not
count. The cursor starts at the centre and is never recentred after that.

Outcomes, one per trial: "hit" (held, then clicked), "no_click" (held, no click in time),
"timeout_reach". `hits` counts "hit" trials.

Targets: uniform over the disc of radius `radius`, at least `minDistance` from the
cursor when the target appears (from the centre for the first one), drawn from a
random.Random(seed). Each trial's position is in its result and in the frame log
(target_x/y); the target number in trigger codes and logs is PURSUIT_TARGET (0), so
trigger = trial*100 + phase.

Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import math
import random
import secrets
from dataclasses import replace

from .state_machine import CLENCH, HOLD_TARGET, MOVE_OUT, REST_TRIGGER, START_TRIGGER, Segment, TaskState, trialTrigger

PURSUIT_TASK = "random_pursuit"
PURSUIT_TARGET = 0
LIVE_PHASES = (MOVE_OUT, HOLD_TARGET)
MAX_DRAWS = 1000


def drawTarget(rng: random.Random, radius: float, cursor: tuple[float, float], minDistance: float) -> tuple[float, float]:
    """A point uniform over the disc of this radius, at least minDistance from the cursor
    (or, if none is found in MAX_DRAWS tries, the farthest drawn)."""
    best, bestD = (0.0, 0.0), -1.0
    for _ in range(MAX_DRAWS):
        r, a = radius * math.sqrt(rng.random()), 2 * math.pi * rng.random()
        p = (r * math.cos(a), r * math.sin(a))
        d = math.hypot(p[0] - cursor[0], p[1] - cursor[1])
        if d >= minDistance:
            return p
        if d > bestD:
            best, bestD = p, d
    return best


class PursuitSchedule:
    """The seed, and a target number per trial (all PURSUIT_TARGET), for the session file."""

    def __init__(self, nTrials: int, seed: int | None = None) -> None:
        if nTrials <= 0:
            raise ValueError("nTrials must be positive.")
        self.nTrials = nTrials
        self.seed = seed if seed is not None else secrets.randbits(32)
        self.targets = [PURSUIT_TARGET] * nTrials

    def __len__(self) -> int:
        return self.nTrials

    def __getitem__(self, trialIdx: int) -> int:
        return self.targets[trialIdx]


class PursuitStateMachine:
    """
    Parameters
    ----------
    config : dict
        Validated random_pursuit config.
    schedule : PursuitSchedule
        Number of trials and seed.
    """

    closedLoop = True

    def __init__(self, config: dict, schedule: PursuitSchedule) -> None:
        self.config = config
        self.schedule = schedule
        self.radius = config["radius"]
        self.targetPositions: dict = {}  # no fixed targets
        self._phases = config["phases_ms"]
        self._tolerance = config["holdTolerance"]
        self._timeout = config["reachTimeout_ms"]
        self._minDistance = config["minDistance"]
        self._rng = random.Random(schedule.seed)

        self.segments: list[Segment] = []
        self.results: list[dict] = []
        self.hits = 0

        self._kind = None
        self._trialIdx = -1
        self._phase = 0
        self._phaseStart = 0.0
        self._target = (0.0, 0.0)
        self._start = (0.0, 0.0)
        self._appear = 0.0
        self._reachTime = None
        self._holdDone = None
        self._clicked = False
        self._recenter = False

    @property
    def duration_ms(self) -> int:
        return self.segments[-1].end_ms if self.segments else 0

    @property
    def duration_s(self) -> float:
        return self.duration_ms / 1000

    def click(self) -> None:
        """The decoder's click fired; it counts only in the clench phase."""
        self._clicked = True

    def _enter(self, kind: str, t_ms: float, phase: int = 0) -> None:
        start = int(round(t_ms))
        if self.segments:
            last = self.segments[-1]
            self.segments[-1] = replace(last, duration_ms=start - last.start_ms)
        trial = 0
        if kind == "trial":
            trial = self._trialIdx + 1
            trigger = trialTrigger(trial, PURSUIT_TARGET, phase)
        else:
            trigger = REST_TRIGGER if kind == "rest" else START_TRIGGER
        self.segments.append(Segment(len(self.segments), kind, start, 0, trial, PURSUIT_TARGET if trial else 0,
                                     phase, trigger))
        self._kind, self._phase, self._phaseStart = kind, phase, t_ms
        self._clicked = False  # a click counts only in the phase it came in

    def _beginTrial(self, t_ms: float, cursor: tuple[float, float]) -> None:
        self._trialIdx += 1
        self._start = cursor
        self._target = drawTarget(self._rng, self.radius, cursor, self._minDistance)
        self._appear = t_ms
        self._reachTime = self._holdDone = None
        self._enter("trial", t_ms, MOVE_OUT)

    def _endTrial(self, t_ms: float, outcome: str) -> None:
        self.hits += outcome == "hit"
        tx, ty = self._target
        self.results.append({
            "trial": self._trialIdx + 1,
            "target": PURSUIT_TARGET,
            "target_x": tx,
            "target_y": ty,
            "start_x": self._start[0],
            "start_y": self._start[1],
            "distance": math.hypot(tx - self._start[0], ty - self._start[1]),
            "outcome": outcome,
            "target_hit": outcome != "timeout_reach",
            "clicked": outcome == "hit",
            "reach_ms": self._reachTime,
            "hold_done_ms": self._holdDone,
            "click_ms": int(round(t_ms - self._phaseStart)) if outcome == "hit" else None,
            "end_ms": int(round(t_ms)),
        })
        if self._trialIdx + 1 >= len(self.schedule):
            self._enter("done", t_ms)
        elif self.config["rest_ms"] > 0:
            self._enter("rest", t_ms)
        else:
            self._beginTrial(t_ms, self._cursor)

    def _step(self, t_ms: float, cursor: tuple[float, float]) -> str:
        elapsed = t_ms - self._phaseStart
        if self._kind == "start":
            if elapsed >= self.config["start_ms"]:
                self._recenter = True  # start the first reach from the centre
                self._beginTrial(t_ms, (0.0, 0.0))
        elif self._kind == "rest":
            if elapsed >= self.config["rest_ms"]:
                self._beginTrial(t_ms, cursor)
        elif self._kind == "trial":
            tx, ty = self._target
            onTarget = math.hypot(cursor[0] - tx, cursor[1] - ty) <= self._tolerance
            if self._phase == MOVE_OUT:
                if onTarget:
                    if self._reachTime is None:
                        self._reachTime = int(round(t_ms - self._appear))
                    self._enter("trial", t_ms, HOLD_TARGET)
                elif t_ms - self._appear >= self._timeout:
                    self._endTrial(t_ms, "timeout_reach")
                    return "timeout_reach"
            elif self._phase == HOLD_TARGET:
                if not onTarget:
                    self._enter("trial", t_ms, MOVE_OUT)
                elif elapsed >= self._phases["holdTarget"]:
                    self._holdDone = int(round(t_ms - self._appear))
                    self._enter("trial", t_ms, CLENCH)
            elif self._phase == CLENCH:
                if self._clicked:
                    self._endTrial(t_ms, "hit")
                    return "hit"
                if elapsed >= self._phases["clench"]:
                    self._endTrial(t_ms, "no_click")
                    return "no_click"
        return ""

    def update(self, t: float, cursor: tuple[float, float]) -> TaskState:
        """Advance to time t (seconds since task start) given where the cursor is now."""
        t_ms = t * 1000
        self._recenter = False
        self._cursor = cursor
        if self._kind is None:
            self._enter("start", 0.0)
        outcome = self._step(t_ms, cursor) if self._kind != "done" else ""

        common = dict(recenter=self._recenter, outcome=outcome, hits=self.hits, returns=None)
        if self._kind == "done":
            return TaskState(None, "done", 0, 0, 0, START_TRIGGER, False, None, None, 0.0, 0.0,
                             cursorLive=False, **common)
        seg = self.segments[-1]
        if self._kind != "trial":
            return TaskState(seg, self._kind, 0, 0, 0, seg.trigger, False, None, None, 0.0, 0.0,
                             cursorLive=False, **common)
        tx, ty = self._target
        return TaskState(seg, "trial", seg.trial, PURSUIT_TARGET, seg.phase, seg.trigger, True, tx, ty, tx, ty,
                         cursorLive=seg.phase in LIVE_PHASES, **common)


# ---------------------------------------------------------------- free cursor

FREE_TASK = "free_cursor"


class FreeCursorStateMachine:
    """
    Free cursor (closed loop only): no targets. The START screen (start_ms, the decoder's
    calibration), then one segment of duration_s in which the decoder moves the cursor
    freely, for trying a decoder and tuning it live (gain, Kalman memory and process scale
    keys, logged in the session file). Clicks are shown and logged but select nothing.
    The segment is trial 1, phase MOVE_OUT (trigger 103); there are no trial results.
    """

    closedLoop = True

    def __init__(self, config: dict, schedule: PursuitSchedule) -> None:
        self.config = config
        self.schedule = schedule
        self.radius = config["radius"]
        self.targetPositions: dict = {}
        self.segments: list[Segment] = []
        self.results: list[dict] = []
        self.hits = 0
        self._kind = None
        self._phaseStart = 0.0
        self._recenter = False

    @property
    def duration_ms(self) -> int:
        return int(self.config["start_ms"] + 1000 * self.config["duration_s"])

    @property
    def duration_s(self) -> float:
        return self.duration_ms / 1000

    def click(self) -> None:
        """Clicks select nothing here (the widget flashes them and the logger keeps them)."""

    def _enter(self, kind: str, t_ms: float) -> None:
        start = int(round(t_ms))
        if self.segments:
            last = self.segments[-1]
            self.segments[-1] = replace(last, duration_ms=start - last.start_ms)
        if kind == "trial":
            seg = Segment(len(self.segments), kind, start, 0, 1, PURSUIT_TARGET, MOVE_OUT,
                          trialTrigger(1, PURSUIT_TARGET, MOVE_OUT))
        else:
            seg = Segment(len(self.segments), kind, start, 0, 0, 0, 0, START_TRIGGER)
        self.segments.append(seg)
        self._kind, self._phaseStart = kind, t_ms

    def update(self, t: float, cursor: tuple[float, float]) -> TaskState:
        """Advance to time t (seconds since task start)."""
        t_ms = t * 1000
        self._recenter = False
        if self._kind is None:
            self._enter("start", 0.0)
        elapsed = t_ms - self._phaseStart
        if self._kind == "start" and elapsed >= self.config["start_ms"]:
            self._recenter = True
            self._enter("trial", t_ms)
        elif self._kind == "trial" and elapsed >= 1000 * self.config["duration_s"]:
            self._enter("done", t_ms)

        common = dict(recenter=self._recenter, outcome="", hits=None, returns=None)
        if self._kind == "done":
            return TaskState(None, "done", 0, 0, 0, START_TRIGGER, False, None, None, 0.0, 0.0,
                             cursorLive=False, **common)
        seg = self.segments[-1]
        if self._kind == "start":
            return TaskState(seg, "start", 0, 0, 0, seg.trigger, False, None, None, 0.0, 0.0,
                             cursorLive=False, **common)
        return TaskState(seg, "trial", 1, PURSUIT_TARGET, MOVE_OUT, seg.trigger, False, None, None, 0.0, 0.0,
                         cursorLive=True, **common)
