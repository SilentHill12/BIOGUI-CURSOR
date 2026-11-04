"""
Configuration of the center-out task: loading and validation.

JSON structure (all durations in milliseconds, all lengths in workspace units,
where the workspace is the square [-1, 1] x [-1, 1]):

{
    "task": "center_out_8",
    "nTrials": 64,
    "nTargets": 8,
    "radius": 0.7,
    "targetSize": 0.12,
    "cursorSize": 0.06,
    "phases_ms": {"holdCenter": 1000, "cue": 500, "moveOut": 1000,
                  "holdTarget": 1000, "moveBack": 1000, "holdEnd": 500},
    "rest_ms": 2000,
    "start_ms": 10000,
    "seed": null,
    "source": "scripted",
    "instruction": "Follow the dot with your tongue tip."
}

Optional keys:
- "instruction": line shown under START (default: no line);
- "frameRate_hz": display/log rate (default 60);
- "screen": index of the screen to show the task on (default: a screen other
  than the one with the main window, if there is one);
- "fullScreen": show the task full screen (default false: a floating window
  next to BIOGUI's traces, like the teleprompter);
- "windowSize": side of the floating window in pixels (default 700);
- "stayOnTop": keep the floating window above BIOGUI (default true);
- closed loop only ("source": "decoded"; all three required there, and absent or
  null otherwise):
  - "decoder": {"path": decoder JSON, relative paths from the repository folder,
    "gain": multiplies decoded velocity, "deadZone": speeds below it count as zero,
    "smoothing": moving average over this many decoder outputs};
  - "holdTolerance": how close counts as on the target or centre (workspace units);
  - "reachTimeout_ms": time allowed for the reach, and separately for the return.
  In closed loop, phases_ms.moveOut and moveBack are unused; the cursor ends those
  phases. start_ms must be at least 10000: the START screen calibrates the decoder's
  scale, and the headset takes several seconds to start sending.

"targetSize" and "cursorSize" are radii. Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import json

PHASE_KEYS = ("holdCenter", "cue", "moveOut", "holdTarget", "moveBack", "holdEnd")

_REQUIRED = {
    "task",
    "nTrials",
    "nTargets",
    "radius",
    "targetSize",
    "cursorSize",
    "phases_ms",
    "rest_ms",
    "start_ms",
    "seed",
    "source",
}
_OPTIONAL = {
    "instruction": "",
    "frameRate_hz": 60,
    "screen": None,
    "fullScreen": False,
    "windowSize": 700,
    "stayOnTop": True,
    "holdTolerance": None,
    "reachTimeout_ms": None,
    "decoder": None,
}
_SOURCES = ("scripted", "decoded")
MIN_DECODED_START_MS = 10000


def _isInt(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _isNumber(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validateCenterOutConfig(config: dict) -> tuple[dict | None, str]:
    """
    Validate a center-out configuration and fill in optional defaults.

    Returns
    -------
    (config dict or None, error message)
    """
    if not isinstance(config, dict):
        return None, "The configuration must be a JSON object."

    provided = set(config.keys())
    missing = _REQUIRED - provided
    extra = provided - _REQUIRED - set(_OPTIONAL)
    if missing:
        return None, "JSON is missing required keys: " + ", ".join(sorted(missing))
    if extra:
        return None, "JSON contains unknown keys: " + ", ".join(sorted(extra))

    if config["task"] != "center_out_8":
        return None, "'task' must be \"center_out_8\"."
    if not _isInt(config["nTrials"]) or config["nTrials"] <= 0:
        return None, "'nTrials' must be a positive integer."
    if not _isInt(config["nTargets"]) or config["nTargets"] < 2:
        return None, "'nTargets' must be an integer >= 2."
    for key in ("radius", "targetSize", "cursorSize"):
        if not _isNumber(config[key]) or config[key] <= 0:
            return None, f"'{key}' must be a positive number."
    if config["radius"] + config["targetSize"] > 1:
        return None, "'radius' + 'targetSize' must be <= 1 so targets stay in the workspace."

    phases = config["phases_ms"]
    if not isinstance(phases, dict) or set(phases.keys()) != set(PHASE_KEYS):
        return None, "'phases_ms' must have exactly the keys: " + ", ".join(PHASE_KEYS)
    for key in PHASE_KEYS:
        if not _isInt(phases[key]) or phases[key] <= 0:
            return None, f"'phases_ms.{key}' must be a positive integer (milliseconds)."
    for key in ("rest_ms", "start_ms"):
        if not _isInt(config[key]) or config[key] < 0:
            return None, f"'{key}' must be a non-negative integer (milliseconds)."

    seed = config["seed"]
    if seed is not None and (not _isInt(seed) or seed < 0):
        return None, "'seed' must be null or a non-negative integer."
    if config["source"] not in _SOURCES:
        return None, f"'source' must be one of: {', '.join(_SOURCES)}."

    out = dict(config)
    out["phases_ms"] = dict(phases)
    for key, default in _OPTIONAL.items():
        out.setdefault(key, default)

    if not isinstance(out["instruction"], str):
        return None, "'instruction' must be a string."
    if not _isNumber(out["frameRate_hz"]) or not 10 <= out["frameRate_hz"] <= 240:
        return None, "'frameRate_hz' must be a number between 10 and 240."
    if out["screen"] is not None and (not _isInt(out["screen"]) or out["screen"] < 0):
        return None, "'screen' must be null or a non-negative integer."
    for key in ("fullScreen", "stayOnTop"):
        if not isinstance(out[key], bool):
            return None, f"'{key}' must be true or false."
    if not _isInt(out["windowSize"]) or out["windowSize"] < 200:
        return None, "'windowSize' must be an integer >= 200 (pixels)."
    if out["source"] == "decoded":
        return _validateClosedLoop(out)
    for key in ("holdTolerance", "reachTimeout_ms", "decoder"):
        if out[key] is not None:
            return None, f"'{key}' is for the closed loop (\"source\": \"decoded\") and must be null here."

    return out, ""


def _validateClosedLoop(out: dict) -> tuple[dict | None, str]:
    tol = out["holdTolerance"]
    if not _isNumber(tol) or not 0 < tol <= 1:
        return None, "Closed loop needs 'holdTolerance' between 0 and 1."
    if not _isInt(out["reachTimeout_ms"]) or out["reachTimeout_ms"] <= 0:
        return None, "Closed loop needs 'reachTimeout_ms', a positive integer (milliseconds)."
    if out["start_ms"] < MIN_DECODED_START_MS:
        return None, f"Closed loop needs 'start_ms' >= {MIN_DECODED_START_MS}, to calibrate the decoder."
    d = out["decoder"]
    if not isinstance(d, dict) or set(d) != {"path", "gain", "deadZone", "smoothing"}:
        return None, "Closed loop needs 'decoder' with exactly: path, gain, deadZone, smoothing."
    if not isinstance(d["path"], str) or not d["path"]:
        return None, "'decoder.path' must be a file path."
    if not _isNumber(d["gain"]) or d["gain"] <= 0:
        return None, "'decoder.gain' must be a positive number."
    if not _isNumber(d["deadZone"]) or d["deadZone"] < 0:
        return None, "'decoder.deadZone' must be a non-negative number."
    if not _isInt(d["smoothing"]) or d["smoothing"] < 1:
        return None, "'decoder.smoothing' must be a positive integer."
    return out, ""


def loadCenterOutConfig(filePath: str) -> tuple[dict | None, str]:
    """Load a center-out configuration from a JSON file and validate it."""
    try:
        with open(filePath, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return None, f"Could not read JSON: {e}"
    return validateCenterOutConfig(config)
