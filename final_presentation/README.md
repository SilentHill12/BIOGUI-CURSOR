# Final presentation: results and figures

All results are from **subject0** (the user with the most recorded data): open-loop sessions on 2026-11-08 and
2026-11-17, calibrations on 2026-11-18 / 19 / 20, and closed-loop runs on 2026-11-17 to 2026-11-20.
Every number below is produced by a script in `scripts/`; nothing was copied by hand.

```
figures/   PNG (for slides) and SVG (editable) of every figure
results/   the numbers behind them (JSON / CSV); results/preds/ holds model predictions
scripts/   one script per analysis; style.py sets the shared look
```

## Figures by slide

| Slide | Figure | What it shows | Key numbers |
|---|---|---|---|
| Sensing (data collected) | `data_table` | Every subject0 session by kind: training recordings, daily calibrations, live center-out, live random targets, laptop mouse; per-session list in `results/data_sessions.csv` | **36** sessions over 6 days, **987** trials, **206** min, 1.6 GB of EMG |
| Sensing (data collection) | `prompter_rest`, `prompter_target`, `prompter_clench`, `prompter_return`, `prompter_strip` | The on-screen prompter, drawn by the task's own widget: target lit with the cursor still at the centre, cursor on the target, CLENCH cue, cursor on its way back (the arrows are added for the slide) | 8 targets, 16-trial calibration config |
| Results (subject0) | `table_subject0_open`, `table_subject0_closed` | Offline: same session, new day with and without calibration. Live: center-out 4 / 8 targets, final day, random targets, laptop mouse | 90% / 41% / 83%; 455/486 targets, final day 128/128, 0 false clicks |
| Results (everyone) | `table_everyone_open`, `table_everyone_closed` | Same offline protocol for every subject (`scripts/everyone.py`: CNN on their one recording, leave-one-block-out, 3 seeds), and every live center-out run | offline 91 / 48 / 85% (subjects 0 / 1 / 2); live subject2 28/40 targets (4 targets, runs stopped early) |
| Results (everyone, figure) | `everyone` | Left: offline direction accuracy per subject (mean of 3 seeds, SD bars). Right: live targets reached per run (dots) and pooled (bars) | 91 / 48 / 85%; live 455/486, 61/64, 28/40 |
| Existing work | `landscape_no_us` | Information rate vs how invasive each option is (mouse, eye gaze, head pointer, Tongue Drive, BrainGate, Neuralink) | sources in `results/literature.json` |
| Sensing / pipeline | `raw_to_features` | Raw EMG of one trial, the filtered signal with its 200 ms RMS envelope, and the processed feature (dB above rest, all channels, mean of 8 trials) for the Up and Down (tongue back) targets | Up: N0 / N1 / N6 about +9-10 dB, N3 / N4 +4; Down: N3 / N4 +22 dB, N0 / N1 / N6 under +3 |
| Sensing (mapping) | `mouth_map` | Mouth seen from above next to the 8-target screen: tongue out = up, back toward the throat = down, left / right cheek = left / right, diagonals in between | mapping as confirmed by the team for subject0 (not written in the session notes) |
| Sensing | `emg_fingerprints` | Activation of each working channel (ear, neck) for each of the 8 tongue directions and the jaw clench | clench: ear channels about +20 dB; tongue: mostly neck |
| Sensing | `direction_decodability` | A linear classifier on 1 s of relative channel pattern names the direction of held-out trials | **94%** of 64 trials (chance 12.5%); errors only between neighbours |
| Ear vs neck | `channels` | CNN trained on ear only / neck only / both | direction 67 / 85 / **90%**; false clicks 0.20 / **1.00** / **0.03** per min; all 64 clenches caught in each |
| Pipeline | `latency_budget` | Muscle activity to cursor on screen | **≈174 ms** (200 ms windows), **≈113 ms** (100 ms windows); both 32/32 live |
| Features | `features` | Log RMS vs channel ratios + loudness vs + line length; same day, replayed closed loop, new day | line length best: **91% / 52% / 46%** |
| Decoders | `decoders` | Ridge, Kalman, MLP, GRU, CNN, CNN + Kalman, CNN with 6 s memory | same day within 22.5 deg: 44 / 51 / 83 / 86 / **90** / 89 / 92%; cost all under 0.5 ms |
| Decoders (general audience) | `decoders_simple` | Same-day accuracy only, five decoders with plain names | 44 / 51 / 83 / 86 / **90%** |
| Final results | (numbers) `results/closed_loop_runs.csv`, day 11-20 | The last day's four live runs with the CNN decoders | **128/128** targets hit and returned, **128/128** clicks, **0** accidental clicks in 23 min, median 2.0 s per target |
| Calibration | `calibration_curve` | Accuracy on a new day vs number of calibration trials | **42% → 83%** with 8 trials (1 per direction, ~90 s) → 87% with 24; same-session accuracy 90%; error bars: range over the 2 days |
| Closed loop | `closed_loop_timeline` | Every 8-target closed-loop run, Nov 17-20, with what changed | **24/32 → 32/32**; 7 runs at 32/32; 455/486 targets overall; median reach ~2 s |
| Closed loop | `closed_loop_paths` | Cursor paths: best center-out run, random-target run | 32/32 hit and returned; 22/24 random targets |
| Closed loop (video) | `pursuit_replay.gif`, `pursuit_replay_clench.png` | Replay of the live random-target run (2026-11-18 19:32, trials 4-7) drawn frame by frame by the task's own widget from the cursor and decoder logs, real time | 4 targets reached and clicked in 15 s |
| Bits/s | `landscape` | Same as the existing-work figure, with this work | **0.9 bits/s** median Fitts throughput (best run 1.2) |
| Click | `clicks_closed_loop` | Cue-to-click latency, live clench probability | **449/455** prompts clicked, **0.23** false clicks/min over 98 min, median 488 ms from cue (includes reaction) |
| Demo | (numbers) `results/laptop_mouse.json` | Decoder driving the real Windows pointer | **9.1 min** of control, **72** clicks |

## Definitions

- **Direction within 22.5 deg**: share of moving windows (planned speed above 20% of its peak) whose decoded
  velocity points within 22.5 deg of the true movement direction. Chance is 12.5% (45 of 360 deg).
- **Same day**: each block of 8 trials of 2026-11-17 16:07 (64 trials, 8 directions) held out in turn; the model is
  trained on the other 7 blocks plus the two 2026-11-08 sessions. Nothing from the held-out block is used in
  training, including the label lag and the input normalization.
- **Replayed closed loop**: the model trained on all of that data decodes the EMG recorded in the closed-loop run
  that followed (2026-11-17 16:31), scored against the direction from the cursor to its goal. The decoder that
  actually ran live scores 44% on this metric.
- **New day, no recalibration**: the same model on the 2026-11-18 18:56 and 2026-11-19 15:45 calibrations.
- **Fitts throughput**: log2(D / W + 1) / reach time, with D = 0.7 (centre to target) and W = 0.24 (tolerance
  diameter), the ISO 9241-9 style measure used for pointing devices; median per run, then median over runs.
- **Clicks**: the live rule (probability above 0.8 for 100 ms). Closed loop: a hit is the first click from a CLENCH
  cue to 500 ms after it. Offline: from 0.5 s before an EMG burst to its end.
- Seeds: CNN-family, MLP and GRU models are trained with 3 seeds; ridge and Kalman are deterministic.

## Reproduce

From the repository root, with the analysis environment:

```
python tools/align_session.py sessions/subject0/<stamp>        # each subject0 open-loop session
python analysis/eight_target.py prep && python analysis/eight_target.py prep --feats noratios td_ll
python final_presentation/scripts/closed_loop.py
python final_presentation/scripts/fingerprints.py
python final_presentation/scripts/calibration.py
python final_presentation/scripts/latency.py
python final_presentation/scripts/laptop_mouse.py
python final_presentation/scripts/models.py prep
python final_presentation/scripts/models.py run           # ~1-2 h on a laptop GPU (mps)
python final_presentation/scripts/models.py report
python final_presentation/scripts/models_figures.py
python final_presentation/scripts/literature.py
python final_presentation/scripts/mouth_map.py
python final_presentation/scripts/everyone.py run && python final_presentation/scripts/everyone.py report
python final_presentation/scripts/results_tables.py
python final_presentation/scripts/everyone_figure.py
python final_presentation/scripts/raw_to_features.py
python final_presentation/scripts/data_table.py
python final_presentation/scripts/pursuit_video.py         # needs PySide6 (.venv)
python final_presentation/scripts/prompter.py             # needs PySide6 (.venv)
```

## Caveats to say out loud

- One user. The other team members also recorded; one ran it in closed loop and reached about 70% of targets.
- No decoder transfers to a new day without recalibration (about 40% for all). The short calibration is what makes
  the system work day to day.
- The literature bitrates for BrainGate and Neuralink are achieved bitrates on typing / grid tasks, not Fitts
  throughput, and the Neuralink figures are company-reported.
- The live comparison of decoders across closed-loop runs is not head-to-head (different times of day, fatigue);
  the controlled comparison is the offline one in `decoders`.
