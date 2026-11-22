"""
Sidecar files of a center-out session, written next to the BIOGUI recording:

- <base>_cursor_log_<stamp>.csv: one row per display frame;
- <base>_cursor_session_<stamp>.json: config, seed, target order, and the
  planned and observed start of every segment in both clocks;
- closed loop only, <base>_cursor_decoder_<stamp>.csv: one row per decoder output.

<base> is the recording path chosen in BIOGUI (directory + file name, without
extension). With no recording, the files go to a fallback directory without a
prefix. <stamp> uses the same format as BIOGUI's .bio names, but is the task's
start time (BIOGUI stamps the .bio when streaming stops).

t_perf is time.perf_counter() in seconds; t_wall is Unix time in milliseconds.

Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import statistics

from .schedule import IDLE_TARGET, TrialSchedule
from .state_machine import CLENCH, Segment, TaskState, TaskStateMachine

COLUMNS = [
    "t_perf",
    "t_wall",
    "segment",
    "trial",
    "target",
    "phase",
    "trigger",
    "cursor_x",
    "cursor_y",
    "target_x",
    "target_y",
    "planned_x",
    "planned_y",
    "source",
    "outcome",
    "decoded_vx",
    "decoded_vy",
]

DECODER_COLUMNS = ["t_perf", "t_wall", "packet_acq_ts", "device_ts_us", "decoded_vx", "decoded_vy", "process_ms",
                   "clench_p", "clench_engaged", "click"]  # the last three: clench decoders only, else empty

_FLUSH_EVERY = 60


def fileStamp(now: datetime.datetime | None = None) -> str:
    """Timestamp in BIOGUI's .bio file-name format, e.g. 2026-10-23_14-05-09."""
    now = now or datetime.datetime.now()
    return str(now.replace(microsecond=0)).replace(" ", "_").replace(":", "-")


def sidecarPaths(recordingBase: str | None, fallbackDir: str, stamp: str) -> tuple[str, str]:
    """Paths of the frame log (.csv) and session file (.json)."""
    if recordingBase:
        prefix = f"{recordingBase}_"
    else:
        prefix = os.path.join(fallbackDir, "")
    return (
        f"{prefix}cursor_log_{stamp}.csv",
        f"{prefix}cursor_session_{stamp}.json",
    )


def _fmt(x: float | None, digits: int = 6) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def frameIntervalStats(perfTimes: list[float]) -> dict:
    """Median, 99th percentile and max of the frame intervals, in milliseconds."""
    if len(perfTimes) < 3:
        return {"nFrames": len(perfTimes)}
    dts = sorted((b - a) * 1000 for a, b in zip(perfTimes, perfTimes[1:]))
    p99 = dts[min(len(dts) - 1, int(round(0.99 * (len(dts) - 1))))]
    return {
        "nFrames": len(perfTimes),
        "median_ms": statistics.median(dts),
        "p99_ms": p99,
        "max_ms": dts[-1],
    }


class SessionLogger:
    """
    Writer of the two sidecar files.

    Parameters
    ----------
    csvPath, jsonPath : str
        Output paths (see sidecarPaths).
    config : dict
        Validated config.
    schedule : TrialSchedule
        Target order (and seed).
    stateMachine : TaskStateMachine
        Timeline, for the planned segment starts.
    extra : dict
        Anything else to store in the session file (e.g. recording paths).
    """

    def __init__(
        self,
        csvPath: str,
        jsonPath: str,
        config: dict,
        schedule: TrialSchedule,
        stateMachine: TaskStateMachine,
        extra: dict | None = None,
    ) -> None:
        self.csvPath = csvPath
        self.jsonPath = jsonPath
        self._config = config
        self._schedule = schedule
        self._stateMachine = stateMachine
        self._extra = extra or {}

        self._csvFile = None
        self._writer = None
        self._rowsSinceFlush = 0
        self._perf0 = 0.0
        self._wall0_ms = 0.0
        self._observed: dict[int, tuple[float, float]] = {}
        self._frameTimes: list[float] = []
        self._endReason = None
        self._decoderFile = None
        self._decoderWriter = None
        self._decoderRows = 0
        self._clicks: list[dict] = []
        self._tuning: list[dict] = []
        self._systemMouse: list[dict] = []

    @property
    def decoderPath(self) -> str:
        return self.csvPath.replace("cursor_log_", "cursor_decoder_")

    def begin(self, perf0: float, wall0_ms: float) -> None:
        """Open the files; perf0/wall0_ms is the task's time zero in both clocks."""
        os.makedirs(os.path.dirname(os.path.abspath(self.csvPath)), exist_ok=True)
        self._perf0, self._wall0_ms = perf0, wall0_ms
        self._csvFile = open(self.csvPath, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._csvFile)
        self._writer.writerow(COLUMNS)
        if self._stateMachine.closedLoop:
            self._decoderFile = open(self.decoderPath, "w", newline="", encoding="utf-8")
            self._decoderWriter = csv.writer(self._decoderFile)
            self._decoderWriter.writerow(DECODER_COLUMNS)
        self._writeJson(status="running")

    def segmentStarted(self, seg: Segment, perf: float, wall_ms: float) -> None:
        """Record when a segment was first shown (and its trigger set)."""
        self._observed.setdefault(seg.index, (perf, wall_ms))

    def logFrame(
        self,
        perf: float,
        wall_ms: float,
        state: TaskState,
        cursor: tuple[float, float],
        source: str,
        decoded: tuple[float, float] | None = None,
    ) -> None:
        if self._writer is None:
            return
        self._frameTimes.append(perf)
        self._writer.writerow(
            [
                f"{perf:.6f}",
                f"{wall_ms:.3f}",
                state.kind,
                state.trial,
                state.target,
                state.phase,
                state.trigger,
                _fmt(cursor[0]),
                _fmt(cursor[1]),
                _fmt(state.target_x),
                _fmt(state.target_y),
                _fmt(state.planned_x),
                _fmt(state.planned_y),
                source,
                state.outcome,
                _fmt(decoded[0]) if decoded else "",
                _fmt(decoded[1]) if decoded else "",
            ]
        )
        self._rowsSinceFlush += 1
        if self._rowsSinceFlush >= _FLUSH_EVERY:
            self._csvFile.flush()
            self._rowsSinceFlush = 0

    def logDecoder(self, perf: float, wall_ms: float, acq_ts: float, device_ts_us: float,
                   velocity: tuple[float, float], process_ms: float, clench: float | None = None,
                   engaged: bool | None = None, click: bool | None = None) -> None:
        """
        One decoder output: when it came, from which packet, and how long it took; for a
        clench decoder also the clench probability, whether the cursor is frozen for a
        clench, and whether a click fired on this output.
        """
        if self._decoderWriter is None:
            return
        flag = lambda b: "" if b is None else int(b)
        self._decoderWriter.writerow([f"{perf:.6f}", f"{wall_ms:.3f}", f"{acq_ts:.6f}", f"{device_ts_us:.0f}",
                                      _fmt(velocity[0]), _fmt(velocity[1]), f"{process_ms:.3f}",
                                      _fmt(clench, 4), flag(engaged), flag(click)])
        self._decoderRows += 1
        if self._decoderRows % _FLUSH_EVERY == 0:
            self._decoderFile.flush()

    def logClick(self, perf: float, wall_ms: float, device_ts_us: float, clench: float) -> None:
        """A click: when, and what the task was showing (the latest segment)."""
        seg = self._stateMachine.segments[-1] if self._stateMachine.segments else None
        self._clicks.append({
            "t_perf": perf, "t_task_s": perf - self._perf0, "t_wall_ms": wall_ms, "device_ts_us": device_ts_us,
            "clench_p": clench, "segment": seg.kind if seg else None, "trial": seg.trial if seg else 0,
            "target": seg.target if seg else 0, "phase": seg.phase if seg else 0,
        })

    def logTuning(self, perf: float, wall_ms: float, name: str, value: float) -> None:
        """A live change of a decoder setting (gain, kalmanTau_s, kalmanProcessScale) and when it happened."""
        seg = self._stateMachine.segments[-1] if self._stateMachine.segments else None
        self._tuning.append({
            "t_perf": perf, "t_task_s": perf - self._perf0, "t_wall_ms": wall_ms, "setting": name, "value": value,
            "trial": seg.trial if seg else 0, "phase": seg.phase if seg else 0,
        })

    def logSystemMouse(self, perf: float, wall_ms: float, event: str, fields: dict) -> None:
        """System mouse (system_mouse.py): an engage, disengage or OS click (x, y in screen pixels, blocked)."""
        seg = self._stateMachine.segments[-1] if self._stateMachine.segments else None
        self._systemMouse.append({
            "t_perf": perf, "t_task_s": perf - self._perf0, "t_wall_ms": wall_ms, "event": event, **fields,
            "trial": seg.trial if seg else 0, "phase": seg.phase if seg else 0,
        })

    def close(self, reason: str) -> None:
        """Close the frame log and write the final session file."""
        if self._csvFile is None:
            return
        self._csvFile.close()
        self._csvFile, self._writer = None, None
        if self._decoderFile is not None:
            self._decoderFile.close()
            self._decoderFile, self._decoderWriter = None, None
        self._endReason = reason
        self._writeJson(status="finished" if reason == "completed" else "stopped")

    @property
    def frameTimes(self) -> list[float]:
        return self._frameTimes

    def _writeJson(self, status: str) -> None:
        segments = []
        for seg in self._stateMachine.segments:
            observed = self._observed.get(seg.index)
            segments.append(
                {
                    "index": seg.index,
                    "kind": seg.kind,
                    "trial": seg.trial,
                    "target": seg.target,
                    "phase": seg.phase,
                    "trigger": seg.trigger,
                    "duration_ms": seg.duration_ms,
                    "planned_start_perf": self._perf0 + seg.start_ms / 1000,
                    "planned_start_wall_ms": self._wall0_ms + seg.start_ms,
                    "observed_start_perf": observed[0] if observed else None,
                    "observed_start_wall_ms": observed[1] if observed else None,
                }
            )
        sm = self._stateMachine
        session = {
            "status": status,
            "endReason": self._endReason,
            "config": self._config,
            "seed": self._schedule.seed,
            "targetOrder": self._schedule.targets,
            "targetPositions": {str(k): list(v) for k, v in sm.targetPositions.items()},
            "taskStart": {"perf": self._perf0, "wall_ms": self._wall0_ms},
            "plannedDuration_ms": sm.duration_ms,
            "triggerCodes": {
                "start": 0,
                "rest": -999,
                "trial": "trial*100 + target*10 + phase",
                "idleTarget": IDLE_TARGET,
                "clenchPhase": CLENCH,
                "afterEnd": 0,
            },
            "frameIntervals": frameIntervalStats(self._frameTimes),
            "frameLog": os.path.basename(self.csvPath),
            "trials": list(getattr(sm, "results", [])),
            **({"clicks": self._clicks} if self._clicks or "click" in self._extra else {}),
            **({"tuning": self._tuning} if self._tuning else {}),
            **({"systemMouseEvents": self._systemMouse}
               if self._systemMouse or (self._config.get("systemMouse") or {}).get("enabled") else {}),
            **self._extra,
            "segments": segments,
        }
        tmpPath = self.jsonPath + ".tmp"
        with open(tmpPath, "w", encoding="utf-8") as f:
            json.dump(session, f, indent=1)
        os.replace(tmpPath, self.jsonPath)
