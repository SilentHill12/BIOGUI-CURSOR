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

"task" is "center_out_8" or "center_out_4" and must match "nTargets".

Optional keys:
- "phases_ms.clench": after the target hold, the subject clenches their jaw for this
  long, cued on screen, before the return (default: no clench). In closed loop the
  cursor stays frozen on the target during it;
- "idleTrials": add one idle trial per block, in which the subject keeps their tongue
  still and the cursor stays at the centre (default false). Open loop only;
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
    "smoothing": moving average over this many decoder outputs, and for a clench
    decoder (analysis/clench_detect.py --save-model) optionally "clickThreshold" and
    "clickHold_ms", which override the click settings saved with the model; optionally
    "fixedLevel": hold the running level at this value (raw RMS, the mean over kept
    channels, from tools/calibration_level.py) instead of the 30 s running average; for Kalman
    filter decoders ("kalman", "latent_kalman"), optionally "kalmanTau_s", the memory of the
    filter's dynamics (A = exp(-step / tau) I), and "kalmanProcessScale", a factor on its
    process noise W (larger: follows the EMG more, smaller: steadier); both can also be
    changed during the run from the panel};
  - "holdTolerance": how close counts as on the target or centre (workspace units);
  - "reachTimeout_ms": time allowed for the reach, and separately for the return.
  In closed loop, phases_ms.moveOut and moveBack are unused; the cursor ends those
  phases. start_ms must be at least 10000: the START screen calibrates the decoder's
  scale, and the headset takes several seconds to start sending.
- "finetune" (open loop only, default null): the session is a calibration. When it ran
  to the end and streaming then stops, BIOGUI runs tools/finetune_session.py in the
  background: {"subject": folder name in sessions/, "from": CNN checkpoint (.pt) to
  fine-tune, "closedLoopConfig": closed-loop config to point at the new model and load
  when done}. Paths relative to the repository folder. Optional "decoders": more decoders to
  recalibrate on the same calibration, each {"kind": "latent_kalman" (a Kalman filter on the
  fine-tuned CNN's hidden layer, tools/train_latent_kalman.py) or "linear" / "kalman"
  (retrained on the "from" decoder file's sessions plus the calibration,
  tools/train_linear_decoders.py), "from": that decoder file (.json; not for latent_kalman),
  "closedLoopConfig": its closed-loop config, pointed at the new file}.

"targetSize" and "cursorSize" are radii. Pure Python, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import json
import re

from .pointer_assist import DOCK_EDGES, DOCK_MODES
from .system_mouse import SYSTEM_MOUSE_DEFAULTS, TASK_WINDOW_MODES

PHASE_KEYS = ("holdCenter", "cue", "moveOut", "holdTarget", "moveBack", "holdEnd")
CLENCH_KEY = "clench"

_TASKS = ("center_out_8", "center_out_4")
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
    "idleTrials": False,
    "finetune": None,
}
_SOURCES = ("scripted", "decoded")

# Random pursuit (pursuit.py): closed loop only, no fixed targets and no return to the centre
PURSUIT_TASK = "random_pursuit"
_PURSUIT_REQUIRED = {"task", "nTrials", "radius", "targetSize", "cursorSize", "phases_ms", "rest_ms", "start_ms",
                     "seed", "source", "holdTolerance", "reachTimeout_ms", "decoder"}
_PURSUIT_OPTIONAL = {"instruction": "", "frameRate_hz": 60, "screen": None, "fullScreen": False, "windowSize": 700,
                     "stayOnTop": True, "minDistance": 0.3}
PURSUIT_PHASE_KEYS = ("holdTarget", CLENCH_KEY)

# Free cursor (pursuit.FreeCursorStateMachine): closed loop only, no targets, for trying and tuning a decoder
FREE_TASK = "free_cursor"
_FREE_REQUIRED = {"task", "duration_s", "cursorSize", "start_ms", "source", "decoder"}
_FREE_OPTIONAL = {"instruction": "", "frameRate_hz": 60, "screen": None, "fullScreen": False, "windowSize": 700,
                  "stayOnTop": True, "systemMouse": None}
FINETUNE_KEYS = {"subject", "from", "closedLoopConfig"}
FINETUNE_DECODER_KINDS = {"latent_kalman", "linear", "kalman"}
DECODER_KEYS = {"path", "gain", "deadZone", "smoothing"}
DECODER_CLICK_KEYS = {"clickThreshold", "clickHold_ms", "fixedLevel"}
DECODER_KALMAN_KEYS = {"kalmanTau_s", "kalmanProcessScale"}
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
    if config.get("task") == PURSUIT_TASK:
        return _validatePursuit(config)
    if config.get("task") == FREE_TASK:
        return _validateFree(config)

    provided = set(config.keys())
    missing = _REQUIRED - provided
    extra = provided - _REQUIRED - set(_OPTIONAL)
    if missing:
        return None, "JSON is missing required keys: " + ", ".join(sorted(missing))
    if extra:
        return None, "JSON contains unknown keys: " + ", ".join(sorted(extra))

    if config["task"] not in _TASKS:
        return None, "'task' must be one of: " + ", ".join(_TASKS) + "."
    if not _isInt(config["nTrials"]) or config["nTrials"] <= 0:
        return None, "'nTrials' must be a positive integer."
    if not _isInt(config["nTargets"]) or config["nTargets"] < 2:
        return None, "'nTargets' must be an integer >= 2."
    if config["task"] != f"center_out_{config['nTargets']}":
        return None, f"'task' is \"{config['task']}\" but 'nTargets' is {config['nTargets']}."
    for key in ("radius", "targetSize", "cursorSize"):
        if not _isNumber(config[key]) or config[key] <= 0:
            return None, f"'{key}' must be a positive number."
    if config["radius"] + config["targetSize"] > 1:
        return None, "'radius' + 'targetSize' must be <= 1 so targets stay in the workspace."

    phases = config["phases_ms"]
    if not isinstance(phases, dict) or set(phases.keys()) - {CLENCH_KEY} != set(PHASE_KEYS):
        return None, f"'phases_ms' must have the keys {', '.join(PHASE_KEYS)}, and optionally {CLENCH_KEY}."
    for key in phases:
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
    if not isinstance(out["idleTrials"], bool):
        return None, "'idleTrials' must be true or false."
    if out["source"] == "decoded":
        if out["idleTrials"] or out["finetune"] is not None:
            return None, "'idleTrials' and 'finetune' are for open-loop sessions only."
        return _validateClosedLoop(out)
    for key in ("holdTolerance", "reachTimeout_ms", "decoder"):
        if out[key] is not None:
            return None, f"'{key}' is for the closed loop (\"source\": \"decoded\") and must be null here."
    ft = out["finetune"]
    if ft is not None:
        if not isinstance(ft, dict) or set(ft) - {"decoders"} != FINETUNE_KEYS:
            return None, ("'finetune' needs exactly: " + ", ".join(sorted(FINETUNE_KEYS))
                          + " (and optionally 'decoders').")
        if not all(isinstance(ft[k], str) and ft[k] for k in FINETUNE_KEYS):
            return None, "'finetune' values must be non-empty strings."
        err = _validateFinetuneDecoders(ft.get("decoders", []))
        if err:
            return None, err
        if not re.fullmatch(r"[A-Za-z0-9_-]+", ft["subject"]):
            return None, "'finetune.subject' may only contain letters, digits, '_' and '-'."
        if not ft["from"].endswith(".pt"):
            return None, "'finetune.from' must be a CNN checkpoint (.pt)."

    return out, ""


def _validateFinetuneDecoders(decoders) -> str:
    """'' if finetune.decoders is valid, else the reason."""
    if not isinstance(decoders, list):
        return "'finetune.decoders' must be a list."
    for d in decoders:
        if not isinstance(d, dict) or "kind" not in d or d["kind"] not in FINETUNE_DECODER_KINDS:
            return "each of 'finetune.decoders' needs a 'kind': " + ", ".join(sorted(FINETUNE_DECODER_KINDS)) + "."
        keys = {"kind", "closedLoopConfig"} | ({"from"} if d["kind"] != "latent_kalman" else set())
        if set(d) != keys or not all(isinstance(v, str) and v for v in d.values()):
            return f"'finetune.decoders' entry {d['kind']!r} needs exactly: " + ", ".join(sorted(keys)) + " (strings)."
        if d["kind"] != "latent_kalman" and not d["from"].endswith(".json"):
            return f"'finetune.decoders' entry {d['kind']!r}: 'from' must be a decoder file (.json)."
    return ""


def _validateClosedLoop(out: dict) -> tuple[dict | None, str]:
    tol = out["holdTolerance"]
    if not _isNumber(tol) or not 0 < tol <= 1:
        return None, "Closed loop needs 'holdTolerance' between 0 and 1."
    if not _isInt(out["reachTimeout_ms"]) or out["reachTimeout_ms"] <= 0:
        return None, "Closed loop needs 'reachTimeout_ms', a positive integer (milliseconds)."
    if out["start_ms"] < MIN_DECODED_START_MS:
        return None, f"Closed loop needs 'start_ms' >= {MIN_DECODED_START_MS}, to calibrate the decoder."
    d = out["decoder"]
    if not isinstance(d, dict) or not DECODER_KEYS <= set(d) or set(d) - DECODER_KEYS - DECODER_CLICK_KEYS - DECODER_KALMAN_KEYS:
        return None, ("Closed loop needs 'decoder' with: path, gain, deadZone, smoothing, and optionally "
                      "clickThreshold, clickHold_ms, fixedLevel, kalmanTau_s, kalmanProcessScale.")
    if not isinstance(d["path"], str) or not d["path"]:
        return None, "'decoder.path' must be a file path."
    if not _isNumber(d["gain"]) or d["gain"] <= 0:
        return None, "'decoder.gain' must be a positive number."
    if not _isNumber(d["deadZone"]) or d["deadZone"] < 0:
        return None, "'decoder.deadZone' must be a non-negative number."
    if not _isInt(d["smoothing"]) or d["smoothing"] < 1:
        return None, "'decoder.smoothing' must be a positive integer."
    if "clickThreshold" in d and (not _isNumber(d["clickThreshold"]) or not 0 < d["clickThreshold"] < 1):
        return None, "'decoder.clickThreshold' must be a number between 0 and 1."
    if "clickHold_ms" in d and (not _isNumber(d["clickHold_ms"]) or d["clickHold_ms"] < 0):
        return None, "'decoder.clickHold_ms' must be a non-negative number (milliseconds)."
    if "fixedLevel" in d and (not _isNumber(d["fixedLevel"]) or d["fixedLevel"] <= 0):
        return None, "'decoder.fixedLevel' must be a positive number (raw RMS, tools/calibration_level.py)."
    if "kalmanTau_s" in d and (not _isNumber(d["kalmanTau_s"]) or not 0.01 <= d["kalmanTau_s"] <= 5):
        return None, "'decoder.kalmanTau_s' must be a number of seconds between 0.01 and 5."
    if "kalmanProcessScale" in d and (not _isNumber(d["kalmanProcessScale"]) or not 0.01 <= d["kalmanProcessScale"] <= 100):
        return None, "'decoder.kalmanProcessScale' must be a number between 0.01 and 100."
    return out, ""


def _validatePursuit(config: dict) -> tuple[dict | None, str]:
    """A random_pursuit config: phases_ms has holdTarget and clench (the longest wait for a click)."""
    provided = set(config)
    missing = _PURSUIT_REQUIRED - provided
    extra = provided - _PURSUIT_REQUIRED - set(_PURSUIT_OPTIONAL)
    if missing:
        return None, "JSON is missing required keys: " + ", ".join(sorted(missing))
    if extra:
        return None, "JSON contains unknown keys for random_pursuit: " + ", ".join(sorted(extra))
    if config["source"] != "decoded":
        return None, "random_pursuit is closed loop only: 'source' must be \"decoded\"."
    if not _isInt(config["nTrials"]) or config["nTrials"] <= 0:
        return None, "'nTrials' must be a positive integer."
    for key in ("radius", "targetSize", "cursorSize"):
        if not _isNumber(config[key]) or config[key] <= 0:
            return None, f"'{key}' must be a positive number."
    if config["radius"] + config["targetSize"] > 1:
        return None, "'radius' + 'targetSize' must be <= 1 so targets stay in the workspace."
    phases = config["phases_ms"]
    if not isinstance(phases, dict) or set(phases) != set(PURSUIT_PHASE_KEYS):
        return None, f"random_pursuit 'phases_ms' must have exactly: {', '.join(PURSUIT_PHASE_KEYS)}."
    for key in phases:
        if not _isInt(phases[key]) or phases[key] <= 0:
            return None, f"'phases_ms.{key}' must be a positive integer (milliseconds)."
    for key in ("rest_ms", "start_ms"):
        if not _isInt(config[key]) or config[key] < 0:
            return None, f"'{key}' must be a non-negative integer (milliseconds)."
    seed = config["seed"]
    if seed is not None and (not _isInt(seed) or seed < 0):
        return None, "'seed' must be null or a non-negative integer."

    out = dict(config)
    out["phases_ms"] = dict(phases)
    for key, default in _PURSUIT_OPTIONAL.items():
        out.setdefault(key, default)
    if not _isNumber(out["minDistance"]) or not 0 <= out["minDistance"] <= 2 * out["radius"]:
        return None, "'minDistance' must be a number between 0 and 2 x 'radius'."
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
    out.update(idleTrials=False, finetune=None)  # read by the panel and controller for every task
    return _validateClosedLoop(out)


def _validateFree(config: dict) -> tuple[dict | None, str]:
    """
    A free_cursor config: how long the cursor runs (duration_s), the cursor's size, the decoder,
    and optionally "systemMouse" (the decoder also drives the Windows pointer, see system_mouse.py).
    """
    provided = set(config)
    missing = _FREE_REQUIRED - provided
    extra = provided - _FREE_REQUIRED - set(_FREE_OPTIONAL)
    if missing:
        return None, "JSON is missing required keys: " + ", ".join(sorted(missing))
    if extra:
        return None, "JSON contains unknown keys for free_cursor: " + ", ".join(sorted(extra))
    if config["source"] != "decoded":
        return None, "free_cursor is closed loop only: 'source' must be \"decoded\"."
    if not _isNumber(config["duration_s"]) or not 0 < config["duration_s"] <= 3600:
        return None, "'duration_s' must be a number of seconds between 0 and 3600."
    if not _isNumber(config["cursorSize"]) or config["cursorSize"] <= 0:
        return None, "'cursorSize' must be a positive number."
    if not _isInt(config["start_ms"]) or config["start_ms"] < 0:
        return None, "'start_ms' must be a non-negative integer (milliseconds)."
    out = dict(config)
    for key, default in _FREE_OPTIONAL.items():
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
    if out["systemMouse"] is not None:
        mouse, err = _validateSystemMouse(out["systemMouse"])
        if mouse is None:
            return None, err
        out["systemMouse"] = mouse
    # fields every task has (read by the panel, widget and logger); a free cursor has no targets or trials
    out.update(nTrials=1, radius=1.0, targetSize=out["cursorSize"], seed=None, rest_ms=0, idleTrials=False,
               finetune=None, holdTolerance=1.0, reachTimeout_ms=int(1000 * out["duration_s"]) + 1)
    return _validateClosedLoop(out)


def _validateSystemMouse(block) -> tuple[dict | None, str]:
    """The free cursor's optional "systemMouse" block (system_mouse.py): defaults filled in."""
    if not isinstance(block, dict):
        return None, "'systemMouse' must be a JSON object or null."
    extra = set(block) - set(SYSTEM_MOUSE_DEFAULTS)
    if extra:
        return None, "'systemMouse' has unknown keys: " + ", ".join(sorted(extra))
    out = {**SYSTEM_MOUSE_DEFAULTS, **block}
    for key in ("enabled", "clicks"):
        if not isinstance(out[key], bool):
            return None, f"'systemMouse.{key}' must be true or false."
    if not _isNumber(out["speed_px_s"]) or not 0 < out["speed_px_s"] <= 20000:
        return None, "'systemMouse.speed_px_s' must be a number of pixels per second between 0 and 20000."
    if not _isInt(out["takeover_px"]) or not 1 <= out["takeover_px"] <= 1000:
        return None, "'systemMouse.takeover_px' must be an integer between 1 and 1000 (pixels)."
    if out["taskWindow"] not in TASK_WINDOW_MODES:
        return None, "'systemMouse.taskWindow' must be one of: " + ", ".join(TASK_WINDOW_MODES)
    if out["dock"] not in DOCK_MODES:
        return None, "'systemMouse.dock' must be one of: " + ", ".join(DOCK_MODES)
    if out["dockEdge"] not in DOCK_EDGES:
        return None, "'systemMouse.dockEdge' must be one of: " + ", ".join(DOCK_EDGES)
    for key, lo, hi in (("dockButton_px", 30, 400), ("lazyRadius_px", 50, 3000), ("snapRadius_px", 0, 500),
                        ("stickyMargin_px", 0, 500), ("stickyMaxSize_px", 10, 5000)):
        if not _isInt(out[key]) or not lo <= out[key] <= hi:
            return None, f"'systemMouse.{key}' must be an integer between {lo} and {hi} (pixels)."
    if not _isNumber(out["sticky"]) or not 0.05 <= out["sticky"] <= 1:
        return None, "'systemMouse.sticky' must be a number between 0.05 and 1 (1: off)."
    if not _isNumber(out["scrollSpeed"]) or not 0 < out["scrollSpeed"] <= 200:
        return None, "'systemMouse.scrollSpeed' must be a number of notches per second between 0 and 200."
    if not _isNumber(out["targetRefresh_s"]) or not 0.05 <= out["targetRefresh_s"] <= 10:
        return None, "'systemMouse.targetRefresh_s' must be a number of seconds between 0.05 and 10."
    return out, ""


def loadCenterOutConfig(filePath: str) -> tuple[dict | None, str]:
    """Load a center-out configuration from a JSON file and validate it."""
    try:
        with open(filePath, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return None, f"Could not read JSON: {e}"
    return validateCenterOutConfig(config)
