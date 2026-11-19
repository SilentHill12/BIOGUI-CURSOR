"""
Jaw-clench "click" detection from a stream of clench probabilities (one per decoder window).

A click fires once the probability has stayed above `threshold` for `holdWindows` windows
after the first one above it, so brief spikes (tongue movements, swallows) do not click.
After a click the detector re-arms only once the probability has been below threshold/2
for `rearmWindows` windows, so one clench gives one click.

`engaged` is True from the first window above the threshold until the detector re-arms
(or until the probability drops back before the hold is reached): the cursor is frozen
while engaged, so it does not drift while the subject clenches.

The offline analysis (analysis/clench_detect.py) uses this same class, so offline and live
clicks follow the same rule. Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

DEFAULT_REARM_WINDOWS = 3


class ClickDetector:
    """
    Parameters
    ----------
    threshold : float
        Clench probability above which a clench may be starting (0-1).
    holdWindows : int
        Windows the probability must stay above the threshold after the first one before
        the click fires (hold time / window step; 0 = click on the first window above).
    rearmWindows : int
        Windows below threshold/2 needed after a click before the next click can fire.
    """

    def __init__(self, threshold: float, holdWindows: int = 0, rearmWindows: int = DEFAULT_REARM_WINDOWS) -> None:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        if holdWindows < 0 or rearmWindows < 1:
            raise ValueError("holdWindows must be >= 0 and rearmWindows >= 1")
        self.threshold = threshold
        self.holdWindows = holdWindows
        self.rearmWindows = rearmWindows
        self.reset()

    def reset(self) -> None:
        self._armed = True
        self._high = 0  # consecutive windows above the threshold while armed
        self._low = 0  # consecutive windows below threshold/2 after a click
        self.clicks = 0

    @property
    def engaged(self) -> bool:
        """A clench is starting or under way: freeze the cursor."""
        return not self._armed or self._high > 0

    def update(self, p: float) -> bool:
        """Feed the next window's clench probability; True if a click fires on it."""
        if self._armed:
            self._high = self._high + 1 if p > self.threshold else 0
            if self._high > self.holdWindows:
                self._armed, self._high, self._low = False, 0, 0
                self.clicks += 1
                return True
        else:
            self._low = self._low + 1 if p < self.threshold / 2 else 0
            if self._low >= self.rearmWindows:
                self._armed = True
        return False
