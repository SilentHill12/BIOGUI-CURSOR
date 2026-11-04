# Center-out sessions: raw data and how to analyse it

This folder holds the raw recordings of the tongue-cursor center-out task, exactly as recorded. Two scripts turn a
session into EMG segmented by trial and phase:

1. `tools/align_session.py` puts every EMG sample on the same clock as the cursor and labels it;
2. `tools/segment_session.py` splits the result by trial, then by phase, and drops bad channels.

Their output goes to `Data/aligned/`, which git ignores; it can always be rebuilt from the raw files here.

## What is in a session folder

`sessions/<subject>/<stamp>/`, where `<stamp>` is the time the task started (e.g. `subject0/2026-10-29_14-51-18`):

| file | what it is |
|---|---|
| `*_<stop time>.bio` | the BIOGUI recording: 16 EMG channels at ~2 kHz, the GAPWatch's battery, block counter and block timestamps, and BIOGUI's trigger channel |
| `*_cursor_log_<stamp>.csv` | one row per display frame (~60 Hz): time, trial, target, phase, trigger, cursor and target position |
| `*_cursor_session_<stamp>.json` | the task config, random seed, target order, and when every phase started |

Only sessions that ran to the end with a non-empty recording are kept here.

## 1. Set up (once)

Clone the repository (private; you need access to `SilentHill12/BIOGUI-CURSOR`):

```bash
git clone https://github.com/SilentHill12/BIOGUI-CURSOR.git
```
```bash
cd BIOGUI-CURSOR
```

You need Python 3.10 or newer with the packages in `requirements.txt`. The scripts import the task code from
`biogui/`, which needs PySide6 even though no window opens. On the lab PC, the `BioGuiGAP_cursor` conda env already
has everything:

```bash
conda activate BioGuiGAP_cursor
```

Anywhere else, build the env from `environment.yml` (Python 3.12, the requirements, PyTorch, pytest, JupyterLab):

```bash
conda env create -f environment.yml
```
```bash
conda activate biogui_cursor
```

Run every command below from the repository's top folder.

## 2. Align a session

```bash
python tools/align_session.py sessions/subject0/2026-10-29_14-51-18
```

It takes a few seconds and prints a summary, e.g. for the first session:

```
subject0 2026-10-29_14-51-18: 1358000 EMG samples x 16 ch, 6790 packets
  sample rate: nominal 2000 Hz, session mean 1994.144 Hz, 1 s local 1993.59-1996.52 Hz (...)
  gaps: 4, 360 samples missing ([85, 85, 85, 105])
  ...
  .bio trigger vs labels (447 of 447 changes matched, ...)
```

It writes three files to `Data/aligned/`:

| file | contents |
|---|---|
| `<subject>_<stamp>_aligned.npz` | one row per EMG sample: `emg` (all 16 channels), `t` (time, Unix s), `t_task` (s since the task started), `kind` (0 outside the task, 1 START screen, 2 trial, 3 rest), `trial`, `target`, `phase`, the displayed and planned cursor, the target position, plus `gaps` and `segment_times` |
| `<subject>_<stamp>_segments.csv` | every phase and rest: trial, target, phase, start and end sample, start and end time |
| `<subject>_<stamp>_alignment.json` | the estimated sample rate, the gaps, the clock offset, and every check the script ran |

## 3. Segment by trial and phase

```bash
python tools/segment_session.py Data/aligned/subject0_2026-10-29_14-51-18_aligned.npz --drop-channels 2 6 7
```

`--drop-channels` takes zero-indexed channel numbers as recorded (0-15). Leave it out to keep all 16. Channels 2, 6
and 7 are the ones dropped for the first sessions; check which channels are bad for the headset you recorded with.

It writes `Data/aligned/<subject>_<stamp>_segmented.npz` and prints each phase's length range and which phases
contain dropped samples.

## 4. Load it in Python

```python
import sys
sys.path.insert(0, "tools")
from segment_session import load_segmented

trials, info = load_segmented("Data/aligned/subject0_2026-10-29_14-51-18_segmented.npz")

info["channels"]               # original channel number of each EMG column, e.g. [0, 1, 3, 4, 5, 8, ..., 15]
len(trials)                    # 64
tr = trials[11]                # trials are in order; trials[11] is trial 12
tr["trial"], tr["target"]      # 12, and its target 1-8
tr["target_x"], tr["target_y"] # target position in the workspace
p = tr["phases"][3]            # phase 3 = move out
p["emg"]                       # (samples, kept channels), int32 as recorded
p["t_task"]                    # time of each sample, s since the task started
p["planned_x"], p["planned_y"] # where the scripted cursor was at each sample
p["gap_samples"]               # samples the headset dropped inside this phase (usually 0)
```

Phases: 1 hold center, 2 cue (target lights up), 3 move out, 4 hold target, 5 move back, 6 hold end. Targets are
numbered 1-8 counterclockwise from the right (1 = right, 3 = up, 5 = left, 7 = down). The workspace is [-1, 1] x
[-1, 1] with y up; see [docs/TONGUE_CURSOR_MAP.md](../docs/TONGUE_CURSOR_MAP.md) for what x and y mean for the
tongue.

The aligned file can be used directly too, without segmenting:

```python
import numpy as np
d = np.load("Data/aligned/subject0_2026-10-29_14-51-18_aligned.npz")
emg_move_out = d["emg"][d["phase"] == 3]       # all move-out samples, all 16 channels
x = d["planned_x"]; y = d["planned_y"]          # regression target, one value per EMG sample
```

## 5. All sessions at once

```bash
for s in sessions/*/*/; do python tools/align_session.py "$s"; done
```
```bash
for f in Data/aligned/*_aligned.npz; do python tools/segment_session.py "$f" --drop-channels 2 6 7; done
```

In Windows PowerShell:

```powershell
Get-ChildItem sessions\*\* -Directory | ForEach-Object { python tools/align_session.py $_.FullName }
```
```powershell
Get-ChildItem Data\aligned\*_aligned.npz | ForEach-Object { python tools/segment_session.py $_.FullName --drop-channels 2 6 7 }
```

## Offline analysis environment

The `environment.yml` env above is all you need to work without the headset. Register it as a Jupyter kernel once:

```bash
python -m ipykernel install --user --name biogui_cursor --display-name "Python (biogui_cursor)"
```

`jupyter lab` then offers "Python (biogui_cursor)". On Apple silicon, PyTorch uses the GPU (`mps`) automatically.
`analysis/decoder_quickstart.py` is a short template for new decoders (ridge baseline plus an editable PyTorch MLP,
leave-one-block-out R² for vx and vy):

```bash
python analysis/decoder_quickstart.py Data/aligned/subject0_2026-10-29_14-51-18_aligned.npz --drop-channels 2 6 7
```

## Things to know before analysing

- **Don't assume 2000 Hz.** The GAPWatch runs at about 1994 Hz and the rate drifts slightly during a session.
  Use `t` / `t_task` for time, not sample index / 2000. Over an 11-minute session the difference is about 2 s.
- **Don't label samples from the `.bio` trigger channel.** BIOGUI attaches each trigger to a whole packet when it
  arrives, so the channel switches 4-285 ms (median 72 ms) before the samples it belongs to. The `trial` / `phase`
  labels from the scripts are right; the trigger channel is only used as a cross-check.
- **Gaps.** The headset occasionally drops a few dozen ms of samples. The scripts find them from its block counter;
  `t` jumps across a gap, `gaps` lists where, and `gap_samples` counts them per phase. Drop or interpolate those
  phases as you prefer.
- **One unknown constant delay.** `t` is late by the fastest packet delivery (around 10 ms), and the screen adds a
  display delay of a frame or so. Both are constant, so a lag search in the EMG-to-cursor regression absorbs them
  together with the tongue's own lag.
- The full method is described at the top of `tools/align_session.py`.

## Adding a session (lab PC)

After recording, with streaming stopped:

```bash
python tools/keep_session.py Data/<subject folder>/<...>_cursor_session_<stamp>.json --subject <ID>
```

It copies the three files here unchanged (refusing sessions that didn't finish or recorded nothing) and prints the
`git add` / `commit` / `push` commands. See [docs/CENTER_OUT.md](../docs/CENTER_OUT.md).
