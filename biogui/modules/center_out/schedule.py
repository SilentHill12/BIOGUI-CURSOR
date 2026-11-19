"""
Trial schedule of the center-out task: which target each trial goes to.

Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import math
import random
import secrets

# "Target" of an idle trial, in the schedule and the trigger code. A single digit that
# no reach target uses, whichever task is running.
IDLE_TARGET = 9


def targetPosition(target: int, nTargets: int, radius: float) -> tuple[float, float]:
    """
    Position of a target in workspace units (y up).

    Target 1 is at 0 deg (right); numbering goes counterclockwise in equal steps.
    """
    angle = 2 * math.pi * (target - 1) / nTargets
    x = radius * math.cos(angle)
    y = radius * math.sin(angle)
    # Snap float noise (e.g. cos(90 deg) = 6e-17) to exact zeros.
    return (0.0 if abs(x) < 1e-12 else x, 0.0 if abs(y) < 1e-12 else y)


class TrialSchedule:
    """
    Block-randomized target order.

    Each block is a shuffle of all targets, plus one idle trial if idle is True. No
    target appears twice in a row, including across a block boundary: if a block would
    start with the target that ended the previous one, that block is reshuffled. If
    nTrials is not a multiple of the block length, the last block is cut short.

    Parameters
    ----------
    nTrials : int
        Number of trials.
    nTargets : int
        Number of targets (>= 2).
    seed : int or None
        RNG seed. If None, one is drawn and kept in the "seed" attribute so the
        order can be rebuilt.
    idle : bool
        Add an idle trial (IDLE_TARGET) to every block.

    Attributes
    ----------
    seed : int
        Seed actually used.
    targets : list of int
        Target (1-based, or IDLE_TARGET) of each trial, in order.
    """

    def __init__(self, nTrials: int, nTargets: int, seed: int | None = None, idle: bool = False) -> None:
        if nTargets < 2:
            raise ValueError("nTargets must be >= 2 to avoid back-to-back repeats.")
        if nTrials <= 0:
            raise ValueError("nTrials must be positive.")

        self.nTrials = nTrials
        self.nTargets = nTargets
        self.seed = seed if seed is not None else secrets.randbits(32)

        rng = random.Random(self.seed)
        targets: list[int] = []
        while len(targets) < nTrials:
            block = list(range(1, nTargets + 1)) + ([IDLE_TARGET] if idle else [])
            rng.shuffle(block)
            while targets and block[0] == targets[-1]:
                rng.shuffle(block)
            targets.extend(block)
        self.targets = targets[:nTrials]

    def __len__(self) -> int:
        return self.nTrials

    def __getitem__(self, trialIdx: int) -> int:
        return self.targets[trialIdx]
