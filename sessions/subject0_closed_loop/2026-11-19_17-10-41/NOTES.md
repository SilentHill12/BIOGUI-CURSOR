# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_latent_kalman_old_subject0_fixed_level.json` (gain 1.2, dead zone 0.09).
- Decoder: **latent Kalman filter on the old model**,
  `clench_subject0_2026-11-17_8targets_level_ratios_ft_2026-11-19_15-45-33_lkf.pt`: the CNN of
  `subject0_closed_loop/2026-11-19_16-30-25` (fine-tuned on `subject0/2026-11-19_15-45-33`) unchanged, with a Kalman
  filter on its last hidden layer (`tools/train_latent_kalman.py --fixed-level 0.0503651`), fitted on that calibration
  (planned velocity) and the 16:30 run (ReFIT labels). Kalman memory 0.1 s, process scale 1.0 (the filter's default
  0.3 was about 35% slower on the 16:30 EMG). Clicks come from the CNN's clench output.
- Fixed level `decoder.fixedLevel` 0.0504 (the calibration's, `tools/calibration_level.py`), as at 16:20 and 16:30.
- Mapping: as in `subject0/2026-11-18_18-22-47`; neckband not moved since the calibration.
- Round 1 of a ReFIT loop: the next run (`2026-11-19_17-22-25`) uses the filter refitted with this run added.
- 32 of 32 targets hit, 31 returned (return after left, trial 24, timed out). Median reach 2.4 s, return 1.9 s.
  Clicks: all 32 CLENCH phases clicked, 3 false clicks. No live tuning.
- Per 8 trials, moving out: speed toward the target 0.32, 0.28, 0.27, 0.25; within ±22.5° 78%, 78%, 70%, 64%.
