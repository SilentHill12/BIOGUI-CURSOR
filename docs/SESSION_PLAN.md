# Cursor sessions: position and velocity decoding

**Status:** sketch from 2026-10-02. Nothing here is built yet: the task window, the target stream to BIOGUI and the Kalman filter decoder are all still to come. Timings and trajectory values are starting points to tune after the first practice runs.

- **Map:** [TONGUE_CURSOR_MAP.md](TONGUE_CURSOR_MAP.md). x = position along the dental arch; y = floor (−1) → seam (0) → palate (+1).
- **Recordings:** `C:\Users\MullerLab\Documents\biogui\Cursor_Data\`. The layout inside isn't decided yet.
- **Recording setup (planned):** BIOGUI records the EMG and the target stream as two signals on the same host clock, just as it records EMG and audio now. The target stream carries target x/y, velocity, block, mode and phase at about 100 Hz.

"Training" means the calibration blocks plus fitting the decoder. The calibration blocks are open loop: the target is on screen but there is no cursor, so the labels come from the target and not from a decoder that hasn't been fit yet.

## Shared start (~10 min)
1. **Headset and signal check.** Find flat channels, which give this headset's drop list (it goes with the headset, not the person).
2. **Rest baseline, 1 min.** Tongue relaxed, teeth just touching. This sets the decoder's zero and noise level.
3. **Map tour, ~3 min, not used for training.** Cued visits to the landmarks so the subject knows where the extremes are.
4. **Practice block, 1 min, not used for training.** It uses the session's own mode.

## Position session (~40 min)
**Calibration (~15 min)**
- **Target:** a smooth wandering path built from a sum of slow sines (initial frequencies 0.05–0.25 Hz). It covers the whole range, reaches the extremes only briefly and sometimes pauses.
- **Subject:** keeps the tongue tip at the map point that matches the target's position on screen.
- **Blocks:** 1D x ×2, 1D y ×2, 2D ×2. Each lasts 2 min, with 30 s rest between blocks (a chance to swallow). 1D x keeps y = 0 (the seam row); 1D y keeps x = 0 (the front column).
- **Labels:** target position (x, y) in each EMG bin, shifted by the best-fitting tongue lag. Rests are left out.

**Fit (~1 min).** In the first sessions, the second block of each type is held out to test the fit.

**Closed-loop test (~10 min).** The cursor shows the decoded position.
- **Pursuit:** a new smooth path, 2 × 2 min.
- **Reach and hold:** targets appear at random spots; reach one and hold 0.5 s inside it. 2 × 2 min.

**Optional velocity check (~3 min):** the same decoder drives velocity mode (cursor velocity = gain × decoded map position). This tests whether one decoder can serve both modes.

## Velocity session (~45 min)
**Extra practice (~2 min).** Velocity control takes more getting used to.

**Calibration (~15 min)**
- **Target:** moves in segments: speed up, travel in one direction, slow down, stop for 1–2 s, then turn a new direction. Each move lasts about 1–3 s.
- **Speeds must vary:** the speed ramps up and down within each segment, and peak speeds differ between segments. With a single fixed speed, the decoder only learns direction and on/off, which is classification.
- **Subject:** pushes the tip toward the matching landmark, further for faster, and returns to centre when the target stops.
- **Blocks:** 1D x ×2 (±x), 1D y ×2 (±y), 2D ×2 (8 directions). Each lasts 2 min, with 30 s rest between.
- **Labels:** target velocity (vx, vy) in each EMG bin, lag-shifted. The stops are kept with velocity 0, because they teach the decoder what "stop" looks like.

**Fit (~1 min).** Held-out blocks as in the position session.

**Closed-loop test (~12 min).** The decoded output sets the cursor's velocity, and the position is its running sum.
- **Reach and hold:** centre-out to 8 targets, then random targets; hold 0.5 s inside the target.
- **Rest check:** a cued rest, to measure drift.
- **Dead zone:** a small dead zone near centre stops decoder bias from adding up into drift. Its size gets tuned in practice.

## Measures
**Offline (calibration blocks)**
- Held-out correlation and R² per axis, after the lag search; the best lag itself.
- **Continuity:** decoded against target across the range. Is the curve smooth, or does it jump between a few levels?
- **Direction:** whether up and down come out with the right sign, not just the right distance from centre.
- **Diagonals:** fit on the 1D blocks only, then predict the 2D block.
- **Learning curve:** held-out accuracy against minutes of training data. This tells us whether 2 min per block is enough.

**Closed loop**
- **Pursuit:** correlation and R² per axis, RMS error, lag (the peak of the cross-correlation).
- **Reach and hold:**
  - success rate (reach and hold before a timeout);
  - time to target;
  - path efficiency (straight-line distance / path length);
  - overshoot (time from first entering the target to a successful hold);
  - jitter while holding (SD of the cursor).
- **Velocity mode:** drift at rest (cursor speed during the rest cue).

## Order and fatigue
- Position and velocity are separate sessions, because the tongue tires. Position goes first, since its labels are the most natural.
- In position mode, holding the extremes (the floor and palate rows, the last molars) takes effort. The target touches them only briefly.

## Still open
- The display: a task window on this laptop, as recommended.
- Latency, with a local decoder preferred.
- The file layout inside `Cursor_Data`.
- The exact trajectory parameters, the target size and the hold radius.
- The timeout for reaching a target.
