# Session notes

- Subject: subject0. Calibration (`configs/center_out_4_calibration_subject0.json`): center_out_4, open loop, 16
  trials (4 per direction) with the CLENCH cue. Kept and fine-tuned automatically by BIOGUI after streaming stopped.
- Mapping: left and right as in `subject0/2026-10-29_14-51-18`; down is the motion that was up on 10-29; up is the
  motion first recorded on 2026-11-08 (as in `subject0/2026-11-08_16-35-47`).
- Headset gaps: 1.3 s missing in 2 gaps; the phases they fall in (1.8 s, trial 4) are left out of fine-tuning.
- Fine-tuned at the time from `clench_subject0_2026-11-08_16-16-10.pt`. Later the same day it was used to fine-tune
  `clench_subject0_2026-11-08_two_sessions_level_ratios.pt` (channel ratios plus a loudness input, trained on both
  11-08 sessions) into `..._level_ratios_ft_2026-11-17_15-08-37.pt` (models are not in git), the model of
  `subject0_closed_loop/2026-11-17_15-44-42`. Check for that model (each 8-trial block scored by a model tuned on the
  other): within ±22.5°, reach trials, clicks: re-standardized 83%, 88%, 16 of 16, 0.7 false per minute;
  fine-tuned 77%, 88%, 14 of 16, 0.7 false per minute.
- An earlier calibration at 14:53 had heavy headset drops (14 s missing) and is not kept.
