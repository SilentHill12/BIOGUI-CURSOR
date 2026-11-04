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

## What gets recorded

- **Trigger** (in the `.bio`): `0` on the START screen and after the end, `trial*100 + target*10 + phase` during
  trials (trial 1-64, target 1-8 counterclockwise from the right, phase 1-6), `-999` during rests. It is set at the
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

**Config vs decoder settings.** Gain, dead zone and smoothing can be changed in the config at any time. Window length
and history are part of the decoder file, because they must match training.

**Adding a decoder (MLP, CNN):** write a `Decoder` subclass with `predict()` and add it to `DECODER_KINDS` in
`decoder.py`. Nothing else changes. Decoding runs on BIOGUI's main thread, so `predict()` must be fast; the decoder
log's `process_ms` column shows the time per packet.

**Task timing.** The cursor is frozen at the center during hold-center, cue and rest, and moves in the other phases. A
trial's outcome is `hit`, `timeout_reach` or `timeout_return`. The START screen calibrates the decoder, so it has to
last at least 10 s, and the subject should rest during it.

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

**CPU and GPU:** on this PC, training uses the GPU automatically, given a CUDA build of PyTorch (`BioGuiGAP_cursor` has
one: `pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132`). Live decoding runs on the
CPU: the CNN takes under a millisecond per output there, and a GPU is no faster at this size.

**What gets written:** the usual frame log and session file (now with `trials`, `decoder`, `decoded_vx/vy`), plus
`<recording>_cursor_decoder_<stamp>.csv` with one row per decoder output. `keep_session.py` keeps it too;
`align_session.py` doesn't support closed-loop sessions yet.

A mid-session break is one more segment kind in `TaskStateMachine._buildTimeline`.
