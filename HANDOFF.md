# Handoff: eight-target center-out task (tongue cursor)

Written 2026-10-22 for a sibling session. Grace's decisions are marked **(Grace)**; everything else is a proposal you can
change, but say so in your report.

## What to build

A BIOGUI module, like the teleprompter, that runs the classic eight-target center-out-and-back reach task for the tongue
cursor experiment. It starts when streaming starts. Each trial is 5 s: the cursor idles at the center, one of eight
targets on a circle lights up, the cursor moves to it, holds, and returns to the center. The target order is random.

**Open loop for now (Grace):** the cursor follows a scripted path and the subject tracks it with the tongue. The EMG is
regressed against the known path later. **Closed loop later (Grace):** a decoder will move the cursor. Build it so
closing the loop means adding one class, not rewriting the task (see "Architecture").

## Where to work (Grace)

- Work only in `C:\Users\MullerLab\Documents\biogui_cursor\` (this folder).
- **Never touch** `Documents\biogui` (the live BIOGUI used for speech recordings) or `Documents\biogui_realtime` (the
  speech realtime copy). Both are for speech. Reading them is fine.
- Never touch the `BioGuiGAP` or `BioGuiGAP_realtime` conda envs. Make your own: `conda create -n BioGuiGAP_cursor
  --clone BioGuiGAP`.

### Setup

1. Copy the live BIOGUI's code into this folder: `biogui/`, `interfaces/`, `main.py`, `requirements.txt`, `LICENSE`,
   `README.md`, and whatever else `main.py` needs to run. **Leave out the data:** `Data/`, `Open_Data_Collection*/`,
   `acquisitions/` (recordings and prompt files), the `.zip`s, and the `teleprompter_backup*.py` files. Note in a
   `COPIED_FROM.md` which commit you copied (`git -C ..\biogui rev-parse HEAD`, currently `8a43cd3` on branch `speech`)
   and that the working tree had uncommitted changes to `biogui/modules/teleprompter.py` and
   `interfaces/interface_gapwatch.py`, which you copied as they were.
2. `git init` here and commit the plain copy first, so your changes show as a clean diff. Do not add a remote; ask Grace
   if she wants one.
3. Copy `Documents\biogui_realtime\cursor\TONGUE_CURSOR_MAP.md` and `SESSION_PLAN.md` into `biogui_cursor/docs/`. They
   are the background: what x and y mean for the tongue, and the calibration plan.

## The task (Grace accepted these timings 2026-10-22; easy to change later, so keep them in config)

**Geometry.** Workspace is the square [−1, 1] × [−1, 1] from `TONGUE_CURSOR_MAP.md`: x = tongue-tip position along the
dental arch, y = height (−1 floor, 0 the seam where the tongue crosses from the lower to the upper teeth, +1 palate).
Eight targets on a circle of radius 0.7, at 0°, 45°, …, 315°. Target 1 is at 0° (right), numbering goes
counterclockwise. The radius stays under 1 because the diagonals are combined tongue postures nobody has tested yet;
keep it in config.

**One trial, 5.0 s, six phases:**

| # | phase | duration | cursor |
|---|---|---|---|
| 1 | hold center | 1.0 s | at center, no target shown |
| 2 | cue | 0.5 s | at center; the target lights up |
| 3 | move out | 1.0 s | center → target, minimum-jerk |
| 4 | hold target | 1.0 s | on the target |
| 5 | move back | 1.0 s | target → center, minimum-jerk |
| 6 | hold center | 0.5 s | at center |

Then **2 s rest (Grace)** before the next trial. Show the center with no target during the rest, plus a visibly
different look (e.g. dimmed), so the subject knows it is a rest.

Minimum-jerk: position = start + (end − start)·(10s³ − 15s⁴ + 6s⁵), s = t / T in [0, 1]. Use this, not constant
speed, so movement starts and stops smoothly.

**Session size.** Grace asked for about 5 minutes of data, about 60 trials, in one go. Recommended: **64 trials** (8
blocks of 8) so each target gets the same count, 8 each. That is 64 × 5 s = 5.3 min of trial data and 64 × 7 s = 7.5 min
of wall time, plus the start screen. Make the trial count a config value; confirm 64 vs 60 with Grace.

**Randomization.** Block-randomized: each block of 8 is a shuffle of all 8 targets. No target twice in a row, including
across a block boundary (reshuffle the next block if its first target equals the last one). Seeded RNG; the seed goes in
config (or is drawn and logged if absent).

## Triggers (must match how BIOGUI records)

BIOGUI attaches the current trigger value to each data packet, via `ctrl.setTrigger(value)` on every streaming
controller (see `TeleprompterController` in `biogui/modules/teleprompter.py`). Packets come in at about 10 Hz on the
host, so a trigger marks a phase start to within about 100 ms. That is why the sidecar log below exists.

Proposed codes:
- `0` before the first trial (start screen), as the teleprompter does.
- `trial*100 + target*10 + phase` during trials: trial 1–64, target 1–8, phase 1–6. Example: trial 12, target 3,
  phase 4 → 1234.
- `-999` during rest, the teleprompter's rest code.

Set the trigger at the start of each phase, not only once per trial.

## Sidecar log (the ground truth for the regression)

Next to each recording, write `cursor_log_<timestamp>.csv` with one row per display frame (aim for 60 Hz):
`t_perf` (time.perf_counter), `t_wall` (Unix time, ms), `trial`, `target`, `phase`, `trigger`, `cursor_x`, `cursor_y`,
`target_x`, `target_y`, `source` (`scripted` for now).

Also write `cursor_session_<timestamp>.json`: the full config, the seed, the full target order, and the start time of
every phase in both clocks. These two files plus the trigger column let the path be rebuilt exactly even though BIOGUI's
trigger timing is coarse.

## Config (JSON, loaded like the teleprompter's)

```json
{
  "task": "center_out_8",
  "nTrials": 64,
  "nTargets": 8,
  "radius": 0.7,
  "targetSize": 0.12,
  "cursorSize": 0.06,
  "phases_ms": {"holdCenter": 1000, "cue": 500, "moveOut": 1000, "holdTarget": 1000, "moveBack": 1000, "holdEnd": 500},
  "rest_ms": 2000,
  "start_ms": 10000,
  "seed": null,
  "source": "scripted"
}
```

## Architecture (built to be closed later)

Keep these apart:

1. **`TrialSchedule`**: builds the target order from config and seed. Pure Python, no Qt, unit-tested.
2. **`TaskStateMachine`**: given the current time, says which trial and phase it is, the target, and the *planned*
   cursor position. Pure Python, no Qt, unit-tested.
3. **`CursorSource`**: an interface, `position(t) -> (x, y)`.
   - `ScriptedSource`, now: returns the state machine's planned position.
   - `DecodedSource`, later and **not to be built now**: will return the decoder's output. Leave a stub with a
     docstring only.
4. **`CenterOutWidget`**: Qt drawing only. A fixed-rate QTimer (about 60 Hz) asks the state machine for phase and
   target, asks the source for the cursor, draws, and logs the frame.
5. **`CenterOutController`**: the BIOGUI module (`subscribe`/`unsubscribe`, start on `streamingStarted`, stop on
   `streamingStopped` / `appClosed`, triggers), registered in `module_controller.py` next to the teleprompter. Keep
   the teleprompter registered and unchanged.

Notes for the closed loop later, so the open-loop code doesn't block it:
- The log always records both the planned position (`target_x/y` plus the phase) and the shown cursor (`cursor_x/y`).
  In open loop they agree; in closed loop they won't.
- Don't hard-code that the cursor reaches the target at the end of phase 3. Closed loop will need hit / miss, hold
  tolerance and a timeout. Leave room for those fields in config and log, but don't implement them.

## Display

- Full screen on the subject's monitor, square drawing area centered, dark background.
- Targets: all 8 outlines shown faintly all the time; the active target filled during phases 2–5.
- Cursor: a filled circle in a contrasting color.
- Small trial counter in a corner, e.g. "12 / 64", like the teleprompter's progress caption.
- The y axis must point up (Qt's points down). Write a test for this: target 3 (90°) must be drawn above the center.

## Acceptance checks (report results to Grace with numbers)

1. Unit tests pass for:
   - **TrialSchedule:** each target exactly 8 times in 64 trials, every block of 8 holds all 8 targets, no repeats
     back to back, same seed gives the same order;
   - **TaskStateMachine:** phase boundaries are exact, minimum-jerk endpoints and midpoint are correct, the position
     is continuous across phase boundaries;
   - **The y axis:** up is +y on screen.
2. Dry run with no hardware: a fake streaming controller, or a test harness that records `setTrigger` calls. Check that
   the trigger sequence for a full 64-trial session matches the schedule, and that rest shows −999.
3. Dry run with BIOGUI and the headset if Grace makes one available. Otherwise ask her; don't stream from the headset
   on your own. Check that the `.bio` trigger channel lines up with `cursor_session_*.json` phase starts to within the
   expected ~100 ms.
4. Frame timing: report the median and 99th-percentile frame interval from `cursor_log_*.csv` over a full run.

## Open items for Grace (ask, don't decide)

- 64 trials (8 per target, recommended) or 60.
- Whether to add an optional mid-session break (tongue fatigue over 7.5 minutes).
- Where recordings go. `Documents\biogui\Cursor_Data\` was created on 2026-10-02 for this experiment, but it is inside
  the live repo's folder; she may prefer `biogui_cursor\Data\`.
- Whether the subject should get any instruction screen before START.
