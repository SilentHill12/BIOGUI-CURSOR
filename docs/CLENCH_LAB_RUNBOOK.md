# Runbook: fine-tune the clench decoder on today's recording (lab PC)

For Claude Code on the lab PC. The user records with the headset, then asks you to "take the most recent
recording, segment it and fine-tune the model". Follow these steps in order. Each step says what to check and when to
stop and ask.

## What this is about

The decoder is a causal CNN with three outputs: tongue-cursor velocity (vx, vy) and a jaw-clench probability. A
clench fires one "click" (threshold 0.8, held for 100 ms), and the cursor freezes while the subject clenches. A
model from another day fits poorly because the headset sits differently, so before a closed-loop run it is
fine-tuned on a short recording from that day. Background: [CENTER_OUT.md](CENTER_OUT.md), sections "Closed loop" and
"Jaw-clench clicks".

| item | value |
|---|---|
| repo | `C:\Users\MullerLab\Documents\biogui_cursor`, branch `clench` |
| env | `conda activate BioGuiGAP_cursor` (CUDA PyTorch) |
| subject | `subject2` |
| base model | `models/clench_subject2_2026-11-09_18-29-27.pt` (gitignored: rebuild it in step 2 if missing) |
| calibration config | `configs/center_out_4_calibration_subject2.json` (16 trials with CLENCH, ~3 min) |
| closed-loop config | `configs/center_out_closed_loop_clench_subject2.json` |
| preset | `presets/clench_subject2.json` (records to `Data/subject2/cursor_subject2`) |
| bad channels | 2, 6, 7 (zero-based), same as every session so far |
| subject2 mapping | up = tongue out of the mouth, down = tongue to the back of the throat, right = tongue to the right cheek, left = tongue to the left cheek |
| gesture protocol | on move-out the tongue flicks toward the target and returns to rest when the dot stops; on CLENCH the subject clenches with the tongue at rest; on move-back the tongue flicks the opposite way and returns |

## Rules

- **Ask before any `git commit` or `git push`.** `keep_session.py` prints git commands at the end: do not run them on
  your own.
- Never touch `Documents\biogui` or `Documents\biogui_realtime` (the speech setups) or their conda envs.
- Never start streaming or run BIOGUI with the headset yourself. The user does the recording.
- Confirm which recording you are using with the user before fine-tuning (step 3).
- If anything in the "stop" lists below happens, stop and report. Do not work around it.

Run every command from the repo folder, in PowerShell.

## 1. Set up

```powershell
cd C:\Users\MullerLab\Documents\biogui_cursor
```
```powershell
conda activate BioGuiGAP_cursor
```
```powershell
git status
```
```powershell
git fetch
```
```powershell
git switch clench
```
```powershell
git pull
```
```powershell
python -c "import torch; print('CUDA', torch.cuda.is_available())"
```

**Stop if:** `git status` shows uncommitted changes you did not make (ask before switching branches), or the `clench`
branch does not exist on the remote (it has not been pushed yet). `CUDA False` is not a stop: everything still runs,
only slower. Mention it.

## 2. Make sure the base model exists

```powershell
Test-Path models\clench_subject2_2026-11-09_18-29-27.pt
```

If it prints `False`, rebuild it from the kept 2026-11-09 session (in git). This takes a few minutes:

```powershell
python tools/align_session.py sessions/subject2/2026-11-09_18-29-27
```
```powershell
python analysis/clench_detect.py Data/aligned/subject2_2026-11-09_18-29-27_aligned.npz --drop-channels 2 6 7 --no-velocity-baseline --save-model models/clench_subject2_2026-11-09_18-29-27.pt
```

Its printout should read close to this (the numbers on the GPU can differ slightly from the original Mac run):
`CNN  0.996  50/52  150ms ... 2  0.17`, i.e. about 50 of 52 clenches clicked and about 0.2 false clicks per minute.
**Stop if** the CNN row is far from that (for example under 45/52 or over 1 false click per minute).

## 3. Find the most recent recording

```powershell
Get-ChildItem Data -Recurse -Filter *_cursor_session_*.json | Sort-Object LastWriteTime -Descending | Select-Object -First 5 LastWriteTime, FullName
```

Take the newest and print what it is (put its path in place of `<json>`):

```powershell
python -c "import json,sys; s=json.load(open(sys.argv[1])); c=s['config']; print(s['status'], s.get('endReason'), c['task'], c['nTrials'], 'trials, source', c['source'], ', clench' if 'clench' in c['phases_ms'] else ', NO CLENCH', ', finetune' if c.get('finetune') else '')" "<json>"
```

Show the user the path, the time, and that line, and **ask them to confirm** this is the recording they mean (and that
it is subject2).

**Stop if:**
- status is not `finished` (the run was stopped early);
- source is `decoded` (that is a closed-loop run; for those go to step 9);
- it says `NO CLENCH` (it was recorded with a config without the clench phase, so the clench output cannot be
  fine-tuned on it).

**If BIOGUI already fine-tuned it:** recordings made with the calibration config (`finetune` in the line above)
fine-tune themselves when streaming stops; the BIOGUI panel then says "ready for the closed loop". You can tell by
`models\clench_subject2_2026-11-09_18-29-27_ft_<stamp>.pt` existing, where `<stamp>` is the date-time in the
session file name. In that case still run step 4's channel check on it, then skip to step 6 and report what the
panel showed. Do not fine-tune again.

## 4. Keep, align and check the channels

```powershell
python tools/keep_session.py "<json>" --subject subject2
```

This copies the session into `sessions/subject2/<stamp>/`. Ignore the git commands it prints for now (rules).

```powershell
python tools/align_session.py sessions/subject2/<stamp>
```

Note from its printout: the number of trials labelled, the gaps (samples missing), and "N of N changes matched".

```powershell
python tools/check_channels.py Data/aligned/subject2_<stamp>_aligned.npz --model models/clench_subject2_2026-11-09_18-29-27.pt
```

**Stop if:**
- `keep_session.py` refuses the session;
- `align_session.py` fails, or reports many gaps (more than a handful) or trigger changes that do not match;
- `check_channels.py` prints `MISMATCH` (exit code 1): a channel died, came back, or a different headset was used.
  The model expects exactly 2, 6 and 7 to be bad. Report which channels are flagged and why, and ask.

## 5. Fine-tune

```powershell
python tools/finetune_session.py sessions/subject2/<stamp> --subject subject2 --from models/clench_subject2_2026-11-09_18-29-27.pt --config configs/center_out_closed_loop_clench_subject2.json
```

Always fine-tune from the base model above (not from an earlier fine-tuned one) unless the user says otherwise. The
tool sees that the session is already kept and aligned and does not redo that. It:
1. prints a check: each block of 8 trials scored by a model fine-tuned on the other block(s);
2. fine-tunes on everything and saves `models/clench_subject2_2026-11-09_18-29-27_ft_<stamp>.pt`;
3. points the closed-loop config's decoder path at the new model (only that line changes) and checks that it loads.

It takes under a minute on the GPU for a 16-trial calibration.

**Stop if:** it exits with an error ("channels ... differ", "no clench phase", "no complete .bio"). Report the message.

## 6. Report to the user

Give the user, plainly:
- which recording, how many trials and clenches, gaps;
- the check table, read for them. The velocity rows (`as is`, `re-standardized`, `fine-tuned`) give the percentage of
  moving windows whose decoded direction is within ±45° and ±22.5° of the true one, and the percentage of reach trials
  whose average direction points at the right target. The `clicks` rows give clenches clicked out of clenches, and
  false clicks per minute. `as is` is yesterday's model unchanged, `fine-tuned` is what will be used;
- the new model's path, and that the closed-loop config now points at it.

What to expect, roughly: fine-tuned at least as good as `as is`; clicks on nearly every clench (15/16 or 16/16 for a
16-trial calibration); false clicks around 1 per minute or fewer. A 16-trial calibration has only 2 blocks of 8, so
these numbers are coarse; one missed clench is 1 of 8 per block.

**Flag it (and ask before going on) if:** the fine-tuned rows are clearly worse than `as is` (then the base model may
be the better choice: offer to set the config back to it), fewer than about 3 in 4 clenches are clicked, or false clicks
are above about 2 per minute.

**If the recording is a full session (48 trials or more), also offer a model trained from scratch on it:**

```powershell
python analysis/clench_detect.py Data/aligned/subject2_<stamp>_aligned.npz --drop-channels 2 6 7 --no-velocity-baseline --save-model models/clench_subject2_<stamp>.pt
```

Compare its CNN row (clenches clicked, false/min) and velocity line with the fine-tuning check, and let the user pick.
To point the closed-loop config at the other model:

```powershell
python -c "import sys; sys.path.insert(0, 'tools'); from finetune_session import setConfigModel; print('was', setConfigModel('configs/center_out_closed_loop_clench_subject2.json', 'models/clench_subject2_<stamp>.pt'))"
```

## 7. Session notes

Write `sessions/subject2/<stamp>/NOTES.md` in the same style as the earlier ones (see
`sessions/subject2/2026-11-09_18-29-27/NOTES.md`):

```markdown
# Session notes

- Subject: subject2.
- Task: <center_out_4 calibration, 16 trials, 4 per target, no idle trials | ...>, open loop (scripted cursor). Jaw
  clench after the target hold in every reach trial. Target hold <...> s (see `config` in the session JSON).
- Mapping: up = tongue out of the mouth, down = tongue to the back of the throat, right = tongue to the right cheek,
  left = tongue to the left cheek (as on 2026-11-09). <Ask the user if anything changed.>
- Headset gaps: <from align_session.py, or "No headset gaps.">
- Bad channels: 2, 6, 7 (tools/check_channels.py).
- Fine-tuned `models/clench_subject2_2026-11-09_18-29-27_ft_<stamp>.pt` (not in git) from
  `clench_subject2_2026-11-09_18-29-27.pt`; check: <fine-tuned velocity ±45°, clicks x/y, false/min>.
- <Any earlier runs that day that were stopped and not kept, if the user mentions them.>
```

## 8. Git (ask first)

Show the user what you would commit, and wait for a yes:
- `sessions/subject2/<stamp>/` (the `.bio`, the two sidecar files, `NOTES.md`);
- the closed-loop config, if they want its new decoder path in git (the earlier sessions did this, e.g. "Point
  subject1 closed-loop config at the 2026-11-05 CNN"). Mention that the model itself is not in git, so the path only
  works on this PC.

Message style of the earlier commits: `Add center-out session subject2 <stamp>`. Never add `models/` or `Data/`
(both gitignored). Push only when the user says so.

## 9. After a closed-loop run

The user runs it in BIOGUI: Modules -> Configure center-out task -> Browse config ->
`configs/center_out_closed_loop_clench_subject2.json`, then Start streaming. The task shows "clicks N" in the corner;
each click flashes a white ring and the window's edge.

Afterwards, find the newest session file as in step 3 (its source is `decoded`), confirm it with the user, then:

```powershell
python tools/keep_session.py "<json>" --subject subject2_closed_loop
```
```powershell
python tools/summarize_clicks.py sessions/subject2_closed_loop/<stamp>
```

It prints how many CLENCH phases were shown, how many got a click, latency from the CLENCH cue (it includes the
subject's reaction, about 200 ms), and false clicks per minute with where they happened. CLENCH is only shown after a
target was reached and held, so trials that timed out have none. `align_session.py` does not support closed-loop
sessions; do not run it on them. The decoder's per-window output (velocity, `clench_p`, `click`) is in
`*_cursor_decoder_<stamp>.csv`.

Write `NOTES.md` as in `sessions/subject0_closed_loop/2026-11-08_16-52-46/NOTES.md` (decoder file, gain, dead zone,
smoothing, hold tolerance, timeout, click threshold and hold, target hits and returns, and the click summary), then
step 8 again.

## If something looks off

- Check the pipeline without the headset: replay a kept recording through the real module (about 2.5 minutes; the
  reaches time out because nobody steers, but the clicks should land on the recorded clenches):

  ```powershell
  python tools/replay_closed_loop.py sessions/subject2/<stamp> --config configs/center_out_closed_loop_clench_subject2.json --trials 12
  ```
- Tests: `python -m pytest tests -q`. `tests/test_dry_run.py::test_controller_in_qt_event_loop` and
  `tests/test_finetune.py::test_finished_calibration_starts_finetuning_when_streaming_stops` depend on timing and
  occasionally fail when the machine is busy; re-run them on their own before treating them as broken.
- The offline analysis of a session (detector comparison, threshold and hold sweeps, plot of the probabilities):
  `python analysis/clench_detect.py Data/aligned/subject2_<stamp>_aligned.npz --drop-channels 2 6 7`, outputs in
  `Data/analysis/subject2_<stamp>_clench/`.
