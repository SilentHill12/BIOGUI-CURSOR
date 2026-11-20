# Center-out task (tongue cursor)

Eight-target center-out-and-back task, open loop: the cursor follows a scripted minimum-jerk path and the subject
tracks it with the tongue tip. Code: `biogui/modules/center_out/`. Background: [TONGUE_CURSOR_MAP.md](TONGUE_CURSOR_MAP.md).

## Running it

```bash
conda activate BioGuiGAP_cursor
python main.py
```

At launch, `presets/default.json` loads automatically: GAPWatch on TCP port 3333 recording to
`Data/subject0/cursor_subject0`, and the center-out module ticked with `configs/center_out_8.json`. Change the save path
per subject in the data source's settings, or save a preset per subject with **Presets → Save current setup as
preset…** and launch with `python main.py --preset presets/<file>.json`. `--no-preset` starts empty.

Without a preset:

1. Add the data source as usual and choose where the recording goes.
2. **Modules → Configure center-out task**, then **Browse config** (`configs/center_out_8.json`) and tick the box.

Then:

3. Start streaming. The task opens as a floating square window (`"windowSize"`, default 700 px) that stays above
   BIOGUI, so the traces stay visible beside it. It goes on a screen other than BIOGUI's if there is one (or
   `"screen"` in the config). `"fullScreen": true` makes it full screen; `"stayOnTop": false` lets BIOGUI cover it.
   It shows START and the instruction line for `start_ms`, then runs the trials. **Esc** (with the task window
   focused) closes it early.
4. After the last trial it shows DONE. Stop streaming as usual.

`configs/center_out_test.json` is a 20 s version (8 short trials) for checking the setup.

## Four targets, idle trials and the clench

`configs/center_out_4.json` (**Browse config**) has four targets, 1 right, 2 up, 3 left, 4 down, and two additions.
Either one can be used on its own, in open loop only:

- **Idle trials** (`"idleTrials": true`): each shuffled block has one idle trial per four reaches, so use a multiple of
  5 for `nTrials`. The timing is a reach's without the clench. The cursor stays at the center, and IDLE shows from the
  cue until the end of the return phase. The subject keeps their tongue still. The target code is 9.
- **Clench** (`"clench"` in `phases_ms`): after the target hold, the target and a ring around it turn magenta and
  CLENCH shows, for this long. Then the return plays. The phase code is 7, although it comes fifth: 1, 2, 3, 4, 7, 5, 6.
  That way 5 and 6 mean the same in every session. Idle trials have no clench.

Both are ordinary labels for `align_session.py` and `segment_session.py`. In training, the planned velocity is zero
during idle trials and the clench, so the decoder learns that neither should move the cursor.

## What gets recorded

- **Trigger** (in the `.bio`): `0` on the START screen and after the end, `trial*100 + target*10 + phase` during
  trials (target counterclockwise from the right, or 9 for idle; phase 1-6, or 7 for the clench), `-999` during rests. It is set at the
  start of every segment, within one display frame.
- **`<recording>_cursor_log_<stamp>.csv`**, next to the `.bio`: one row per frame (~60 Hz) with `t_perf`, `t_wall`
  (Unix ms), `segment`, `trial`, `target`, `phase`, `trigger`, `cursor_x/y` (shown), `target_x/y`, `planned_x/y`,
  `source`, `outcome` (empty until the closed loop).
- **`<recording>_cursor_session_<stamp>.json`**: config, seed, target order, and the planned and observed start of
  every segment in both clocks.

`<stamp>` is the task's start time; BIOGUI stamps the `.bio` with the stop time, so the two differ. With no recording
path, the sidecar files go to `biogui_cursor\Data\`.

## Checking a recording's triggers

```bash
python tools/check_trigger_alignment.py Data/subject0/cursor_subject0_cursor_session_<stamp>.json
```

It checks that the `.bio` trigger channel holds the session's trigger sequence and reports the delay from each
`setTrigger` to the first packet carrying the new value (first headset run, 2026-10-23: median 32 ms, max 134 ms,
packets every ~100 ms).

## Aligning EMG and cursor (segmentation)

```bash
python tools/align_session.py sessions/subject0/<stamp>
```

Writes `Data/aligned/<subject>_<stamp>_aligned.npz` (one row per EMG sample: corrected time, trial / target /
phase labels, displayed and planned cursor, target), `_segments.csv` (start and end sample of every phase) and
`_alignment.json` (how the times were built, and the checks). Load with
`d = np.load(path)`, e.g. `d["emg"][d["phase"] == 3]`.

Why not just use the `.bio` as is: the GAPWatch samples at ~1994 Hz, not 2000, and the rate wanders; it drops
blocks now and then, which BIOGUI's joined data hides; and the `.bio` trigger channel changes up to ~285 ms
before the samples it marks (median 72 ms), because a trigger is attached to a whole packet on arrival. The
script times every sample from the headset's own timestamps and labels samples from the session file. See the
header of `tools/align_session.py`.

Then, to split by trial and phase (and drop bad channels, zero-indexed):

```bash
python tools/segment_session.py Data/aligned/subject0_<stamp>_aligned.npz --drop-channels 2 6 7
```

```python
import sys; sys.path.insert(0, "tools")
from segment_session import load_segmented
trials, info = load_segmented("Data/aligned/subject0_<stamp>_segmented.npz")
trials[11]["phases"][3]["emg"]   # trial 12, move out: (samples, kept channels); info["channels"] maps columns
```

Each phase also has `t`, `t_task`, the displayed and planned cursor, and `gap_samples` (headset samples missing
inside it).

## Keeping sessions (upload to GitHub)

Every run lands in `Data/`, which git ignores, test runs included. To keep a real session, after streaming has
stopped:

```bash
python tools/keep_session.py Data/subject0/cursor_subject0_cursor_session_<stamp>.json --subject S01
```

It copies the session file, the frame log and the matching `.bio` (unchanged) into `sessions/S01/<stamp>/` and
prints the `git add` / `commit` / `push` commands. It refuses sessions that did not run to the end (`status` other
than `finished`) and recordings with no samples. The repository is
[SilentHill12/BIOGUI-CURSOR](https://github.com/SilentHill12/BIOGUI-CURSOR) (private).

## Tests and checks

```bash
python -m pytest tests -q
```

```bash
python tools/center_out_timing_run.py --config configs/center_out_8.json --offscreen
```

## Closed loop

Set `"source": "decoded"` in the config (example: `configs/center_out_closed_loop.json`). Each EMG packet then goes
through causal features and a decoder, the decoded velocity moves the cursor, and the cursor ends the movement phases.

| piece | file | what it does |
|---|---|---|
| raw EMG | `StreamingController.rawSignalsReady` | unfiltered packets, as written to the `.bio` |
| features | `live_features.py` | skips the first packet, fills dropouts, filters, 200 ms windows every 50 ms, one scale from the START screen and one running level; also used for training, so a decoder sees what it was trained on |
| decoder | `decoder.py` | a JSON file with the model, its channels and feature settings; `predict()` gives (vx, vy) |
| cursor | `DecodedSource` in `sources.py` | integrates velocity at the display rate; `gain`, `deadZone` and `smoothing` in the config |
| task | `closed_loop.py` | same phases and trigger codes as open loop; `holdTolerance` and `reachTimeout_ms` in the config |

**Live tuning.** During a closed-loop run, the panel's "Live tuning" box (or keys in the task window) steps the gain
(↑ ↓, ×1.1), and for Kalman filter decoders the filter's memory τ ([ ], ×1.25) and process-noise scale
(Page Up / Down, ×1.5; larger follows the EMG more, smaller is steadier). Each change is logged with its time and trial
in the session file's `"tuning"`. The starting values come from the config: `decoder.gain`, and optionally
`decoder.kalmanTau_s` and `decoder.kalmanProcessScale` (Kalman decoders only); the session file records them under
`decoder.dynamics`. Changes are not written back to the config: copy the values you settle on into it.

**Config vs decoder settings.** Gain, dead zone and smoothing can be changed in the config at any time. Window length
and history are part of the decoder file, because they must match training.

**Adding a decoder (MLP, CNN):** write a `Decoder` subclass with `predict()` and add it to `DECODER_KINDS` in
`decoder.py`. Nothing else changes. Decoding runs on BIOGUI's main thread, so `predict()` must be fast; the decoder
log's `process_ms` column shows the time per packet.

**Task timing.** The cursor is frozen at the center during hold-center, cue and rest, and moves in the other phases. A
trial's outcome is `hit` (target and return), `timeout_reach` or `timeout_return`. Target hits and returns are counted
apart: the screen shows `hits` (target reached and held, so `timeout_return` trials count) and `returns` (also back to
the center and held), and each trial in the session file has `target_hit`, `returned`, `reach_ms` and `return_ms`.
The START screen calibrates the decoder, so it has to last at least 10 s, and the subject should rest during it.

**CNN feature settings.** A CNN checkpoint (`analysis/decoder_quickstart.py --save-model`) stores its filters
(`--highpass`, `--lowpass`, `--harmonics`) and whether it uses channel ratios (`--ratios`: each channel's log envelope
minus the mean over channels, which removes overall loudness). The live features read them from the checkpoint; older
checkpoints load with the defaults (20 Hz high-pass, 8 notches, no ratios).

**Jaw-clench clicks.** A clench decoder is the same causal CNN with a third output, the clench probability, trained
on a `center_out_4` session with the clench phase:

```bash
python analysis/clench_detect.py Data/aligned/<subject>_<stamp>_aligned.npz --drop-channels 2 6 7 --save-model models/clench_<subject>_<stamp>.pt
```

It also scores clicks offline (leave-one-block-out) and saves the click settings with the model: a click fires once
the probability has stayed above `--threshold` (default 0.8) for `--hold-ms` (default 100), and the next click needs
the probability below half the threshold for 150 ms. Point a closed-loop config at the `.pt` like any CNN (example:
`configs/center_out_closed_loop_clench_subject2.json`); `decoder.clickThreshold` / `decoder.clickHold_ms` in the config
override the saved settings. Live, the cursor freezes from the first window above the threshold until the detector
re-arms, each click flashes a white ring around the cursor and the window's edge, and the corner counts `clicks`.
Clicks wait until the CNN has a full receptive field (~1.5 s after START). `"clench"` in `phases_ms` now also works in
closed loop: after a held target, CLENCH is cued for that long with the cursor frozen on the target, then the return.
The decoder log gains `clench_p`, `clench_engaged` and `click`, and the session file `click` (settings) and `clicks`
(time, trial and phase of each). Inputs are standardized with one mean and SD over all channels (no per-channel
normalization). The click rule is in `biogui/modules/center_out/click.py`, shared by the offline script.
`tools/finetune_session.py` fine-tunes a clench model too (both outputs, shared normalization; the calibration must
have the clench phase, e.g. `configs/center_out_4_calibration_subject2.json`), and its check adds `clicks` rows.
Step by step on the lab PC: [CLENCH_LAB_RUNBOOK.md](CLENCH_LAB_RUNBOOK.md).

`clench_detect.py --level-ratios` gives the CNN channel ratios (each channel's log envelope minus the mean over
channels) plus that mean as one more input (overall loudness, where the clench is), each standardized on its own;
`--extra <aligned ...>` adds more sessions to training (only the first is scored). On subject0 (2026-11-17) this
decoded direction on a new day far better than the plain log envelopes (83% vs 67% within ±22.5° on that day's
calibration) with the same clicks. A checkpoint with it has 14 inputs for 13 channels; BIOGUI must be restarted after
updating to this code, since the live features are loaded at start.

**Diagonals.** A model trained on the four cardinal targets does not decode diagonals (subject0, 2026-11-17: 17% of
diagonal move-out windows within ±22.5°, against 67% when trained on diagonals too; `analysis/diagonal_test.py`).
Use 8-target sessions for that: `configs/center_out_8_clench.json` (64 trials with the clench, open loop),
`configs/center_out_8_calibration_subject0.json` and `configs/center_out_8_closed_loop_clench_subject0.json`.

**Headset drops in training data.** Phases (and rests) missing more than 10% of their samples get no labels in
training and fine-tuning, and no click scoring; their EMG stays as input context (`compute_envelopes(...,
max_phase_drop=0.1)`). A window inside a gap repeats the previous window. `tools/check_channels.py` flags dead and
duplicate channels against a model's; `tools/summarize_clicks.py` scores the clicks of a closed-loop run.

**Random pursuit.** `"task": "random_pursuit"` (`biogui/modules/center_out/pursuit.py`, e.g. `configs/random_pursuit_subject0.json`) is closed loop only and needs a clench decoder. One target at a time appears at a random spot in the disc of `radius`, at least `minDistance` (default 0.3) from the cursor; reach it straight from wherever the cursor is (no return to the centre), hold it `phases_ms.holdTarget`, then on the CLENCH cue clench to select it, within `phases_ms.clench` (the longest wait for a click). Clicks before the cue do not count. Outcomes per target: `hit` (held and clicked), `no_click`, `timeout_reach` (`reachTimeout_ms` from the target's appearance). `nTrials` is the number of targets; `nTargets`, `idleTrials` and `finetune` do not apply. Each target's position is in the session file's `trials` and the frame log's `target_x/y`; its target number is 0 (trigger `trial*100 + phase`). Score a session with `python tools/score_pursuit.py <cursor_session_<stamp>.json or kept folder>`: hits, reach time, path efficiency, Fitts throughput, click time and false clicks per minute.

**Daily calibration (fine-tuning).** A model from another day decodes poorly until it is calibrated on that day's EMG.
Before a closed-loop run, with the headset on:

1. Load `configs/center_out_4_calibration_subject0.json` in the Center-out task panel and record it (16 trials, 4 per
   direction, about 3 minutes, open loop), same mapping as the model.
2. When the DONE screen shows, press Stop streaming. BIOGUI then fine-tunes in the background (GPU if there is one,
   under a minute) and shows progress and the check in the panel. When it says "ready for the closed loop", the
   closed-loop config, already pointing at the new model, is loaded: start streaming again for the closed loop.

The config's `"finetune"` section says what to fine-tune: `{"subject", "from" (the starting model), "closedLoopConfig"}`.
For another subject, copy the file and change these three. A calibration stopped before the end does not fine-tune,
and the task will not start while a fine-tune is still running. If it fails, the panel says so and the closed-loop
config is left as it was.

**Recalibrating the other decoders at the same time:** an optional `"decoders"` list in `"finetune"` recalibrates more
decoders on the same calibration, after the CNN fine-tune, and points each one's closed-loop config at its new file:
`{"kind": "latent_kalman", "closedLoopConfig": ...}` (Kalman filter on the fine-tuned CNN's hidden layer), and
`{"kind": "linear" | "kalman", "from": "decoders/<file>.json", "closedLoopConfig": ...}` (retrained on that file's sessions
plus the calibration, with its own choices). `configs/center_out_8_calibration_subject0_all_decoders.json` does all
three for subject0 (about a minute in all); then load whichever closed-loop config you want to run:
`center_out_8_closed_loop_{clench,latent_kalman,linear,kalman}_subject0.json`. By hand:
`tools/finetune_session.py ... --also latent_kalman - <config> --also linear decoders/linear_subject0.json <config>`.

The same, by hand (what the panel runs):

```bash
python tools/finetune_session.py Data/<folder>/<prefix>cursor_session_<stamp>.json --subject subject0 --from models/cnn_subject0_2026-11-08_two_sessions.pt --config configs/center_out_closed_loop_subject0.json
```

It keeps the calibration in `sessions/<subject>/<stamp>`, aligns it, prints a check (each 8-trial block scored by a
model fine-tuned on the other: as is, re-standardized only, fine-tuned), saves `models/<model>_ft_<stamp>.pt`, and
changes only the decoder path in the config. Fine-tuning re-standardizes each channel with the calibration's mean and SD
and trains all weights a little further. Then run the closed loop as usual.

**Testing without a headset:**

```bash
python tools/align_session.py sessions/<subject>/<stamp>
```
```bash
python tools/train_placeholder_decoder.py sessions/<subject>/<stamp> --drop-channels 2 6 7 --out decoders/placeholder_subject1.json
```
```bash
python tools/replay_closed_loop.py sessions/<subject>/<stamp> --config configs/center_out_closed_loop.json --trials 4
```

The replay sends a recording's packets through the real module and checks that live and direct decoder outputs match.
It tests the plumbing only: nobody is responding to the cursor, so expect mostly timeouts.

For the whole app with no headset, `tools/fake_gapwatch.py` streams a recording to BIOGUI's TCP port in the headset's
byte format. Start BIOGUI, press Start streaming, then:

```bash
python tools/fake_gapwatch.py sessions/subject0/2026-10-29_14-51-18
```

**Choosing a decoder:** set `decoder.path` in the config, then load that config with **Browse config**. One config per
decoder is the simplest way to switch. It can be a JSON decoder or a CNN checkpoint (`.pt`) from
`analysis/decoder_quickstart.py --save-model`; PyTorch is only needed for a CNN. Example:
`configs/center_out_closed_loop_replay_cnn_subject0.json`.

**Linear and Kalman filter decoders:** `tools/train_linear_decoders.py` trains both on kept sessions (live features):
open-loop sessions with the planned velocity at a per-session label lag, closed-loop runs with ReFIT-style labels (the
decoder speed pointed from the cursor to the goal while outside it, zero in holds, cue, clench and rest;
`analysis/kalman.refit_session`). It prints leave-one-block-out and leave-one-session-out scores, and writes
`decoders/linear_<name>.json` (ridge, `"kind": "linear"`) and `decoders/kalman_<name>.json` (`"kind": "kalman"`,
`KalmanDecoder` in `decoder.py`, fitted by `analysis/kalman.py`). Neither needs PyTorch, and neither detects clenches,
so the clench phase runs but no clicks are made. For subject0:

```bash
python tools/train_linear_decoders.py sessions/subject0/2026-11-08_16-16-10 sessions/subject0/2026-11-08_16-35-47 sessions/subject0/2026-11-17_15-08-37 sessions/subject0/2026-11-17_16-07-15 sessions/subject0/2026-11-18_18-22-47 sessions/subject0/2026-11-18_18-56-20 sessions/subject0_closed_loop/2026-11-17_15-44-42 sessions/subject0_closed_loop/2026-11-17_16-31-37 sessions/subject0_closed_loop/2026-11-18_18-27-33 sessions/subject0_closed_loop/2026-11-18_19-03-36 sessions/subject0_closed_loop/2026-11-18_19-16-11 --name subject0
```

then load `configs/center_out_8_closed_loop_linear_subject0.json` or `..._kalman_subject0.json` (same task as the
8-target CNN config; gain 1.3, and for the Kalman filter memory 0.1 s and process scale 0.3, all adjustable live). For
a new day, record a calibration, keep it, and run the command again with it added (and, after a closed-loop run, with
that run added: ReFIT).

**Latent Kalman decoder:** a Kalman filter that observes a CNN's last hidden layer (32 values per window) instead of the
EMG; the CNN is unchanged and still gives the clench clicks (`LatentKalmanDecoder` in `decoder.py`). After the usual
calibration and fine-tune, fit the filter on that calibration (a few seconds; it prints the filter next to the CNN on
held-out blocks):

```bash
python tools/train_latent_kalman.py models/<fine-tuned clench CNN>.pt sessions/subject0/<calibration stamp> [sessions/subject0_closed_loop/<run> ...]
```

Closed-loop runs added after the calibration are relabelled ReFIT-style, as for the linear decoders; after a run with the
same headset seating, refit with it added. It writes `models/<same name>_lkf.pt`; point `decoder.path` at it
(`configs/center_out_8_closed_loop_latent_kalman_subject0.json` uses the d32 RMS+LL CNN fine-tuned on 2026-11-18 18:56,
fitted on that calibration plus the 19:03 and 19:16 runs; gain 1.3, memory 0.1 s, process scale 0.3). `analysis/latent_kalman.py` compares ways of training such featurizers.

**CPU and GPU:** on this PC, training uses the GPU automatically, given a CUDA build of PyTorch (`BioGuiGAP_cursor` has
one: `pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132`). Live decoding runs on the
CPU: the CNN takes under a millisecond per output there, and a GPU is no faster at this size.

**What gets written:** the usual frame log and session file (now with `trials`, `decoder`, `decoded_vx/vy`), plus
`<recording>_cursor_decoder_<stamp>.csv` with one row per decoder output. `keep_session.py` keeps it too;
`align_session.py` doesn't support closed-loop sessions yet.

A mid-session break is one more segment kind in `TaskStateMachine._buildTimeline`.
