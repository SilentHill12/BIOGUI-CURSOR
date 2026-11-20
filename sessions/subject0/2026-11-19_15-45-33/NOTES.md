# Session notes

- Subject: subject0. Calibration (`configs/center_out_8_calibration_subject0.json`): center_out_8, open loop, 32
  trials (4 per direction) with the CLENCH cue. Kept and fine-tuned automatically by BIOGUI after streaming stopped,
  from `clench_subject0_2026-11-17_8targets_d32_rms_ll_ft_2026-11-18_18-56-20.pt` (dvaish's d32 RMS+LL model,
  already fine-tuned on `subject0/2026-11-18_18-56-20`) into `..._ft_2026-11-19_15-45-33.pt`.
- Mapping: as in `subject0/2026-11-18_18-22-47`. The neckband stayed on for this calibration and all of the day's
  closed loops (`subject0_closed_loop/2026-11-19_15-52-22`, `16-20-49`, `16-30-25`).
- Headset gaps: 85 samples missing in total (about 0.04 s).
- Also used to fine-tune the old model `clench_subject0_2026-11-17_8targets_level_ratios.pt` into
  `..._level_ratios_ft_2026-11-19_15-45-33.pt` (`tools/finetune_session.py`). Check (each 8-trial block scored by a
  model tuned on the others): within ±45°, ±22.5°, reach trials: as is 56%, 43%, 44%; fine-tuned 95%, 88%, 91%; clicks
  32 of 32, 0.51 false per minute.
- Running level over this calibration's trial windows (`tools/calibration_level.py`): median 0.0504 raw RMS (10-90%:
  0.046-0.054). That value is the `decoder.fixedLevel` of the 16:20 and 16:30 closed loops.
- Fixed-level training (B) checked offline on this calibration, each block held out: training the fine-tune with the
  level fixed at 0.0504 instead of the 30 s running level gives the same scores and speed for both models (old: 78-79%
  within ±22.5°, 29-30 of 32 reach trials; d32: 80%, 31 of 32), because during a calibration the running level stays
  close to 0.0504 except in the first stretch of trials. Fixing the level live (A) is enough.
