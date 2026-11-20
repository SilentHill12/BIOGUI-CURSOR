# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_latent_kalman_old_subject0_refit.json` (gain 1.3, dead zone 0.08).
- Decoder: latent Kalman filter on the old model, **refitted (ReFIT)**:
  `clench_subject0_2026-11-17_8targets_level_ratios_ft_2026-11-19_15-45-33_lkf_refit_17-10-41.pt`, the same CNN with
  the Kalman matrices fitted on `subject0/2026-11-19_15-45-33` (planned velocity) plus the closed loops
  `2026-11-19_16-30-25` and `2026-11-19_17-10-41` (ReFIT labels), level fixed at 0.0504. Held-out blocks: 79% within
  ±22.5° (its CNN 77%), speed when the label is 0: 0.009 (CNN 0.017). On the 17:10 EMG it decoded about 10% less speed
  than the round-1 filter, so gain went from 1.2 to 1.3 and the dead zone from 0.09 to 0.08. Kalman memory 0.1 s,
  process scale 1.0.
- Fixed level `decoder.fixedLevel` 0.0504. Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved.
- Round 2 of the ReFIT loop (round 1: `2026-11-19_17-10-41`).
- 32 of 32 targets hit, 31 returned (return after left, trial 17, timed out). Median reach 2.1 s (round 1: 2.4 s),
  return 2.0 s. Clicks: all 32 CLENCH phases clicked, no false clicks (round 1: 3). No live tuning.
- Per 8 trials, moving out: speed toward the target 0.28, 0.24, 0.26, 0.24; within ±22.5° 81%, 74%, 72%, 77% (round 1
  fell to 64% in the last 8 trials).
