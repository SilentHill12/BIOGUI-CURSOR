# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, **16 trials**, config
  `configs/center_out_8_closed_loop_latent_kalman_d32_subject0_fixed_level.json` (gain 2.4, dead zone 0.16).
- Decoder: **latent Kalman filter on dvaish's d32 RMS+LL model**,
  `clench_subject0_2026-11-17_8targets_d32_rms_ll_ft_2026-11-18_18-56-20_ft_2026-11-19_15-45-33_lkf.pt`: the CNN of
  `subject0_closed_loop/2026-11-19_16-20-49` unchanged, with a Kalman filter on its last hidden layer fitted on
  `subject0/2026-11-19_15-45-33` (planned velocity) and the d32 closed loops `2026-11-19_15-52-22` and `16-20-49`
  (ReFIT labels), level fixed at 0.0504. Held-out: 79% within ±22.5° (its CNN 77%). Kalman memory 0.1 s, process scale
  1.0; gain and dead zone scaled from the 16:20 run's (2, 0.2) for the filter's about 15% lower speed. Clicks from the
  CNN's clench output.
- Fixed level `decoder.fixedLevel` 0.0504. Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved.
- Round 1 of a ReFIT loop (round 2: `2026-11-19_17-39-00`).
- 10 of 16 targets hit, 9 returned. Misses: down-left (2), up (3), right (4), up-right (5), up-left (8, 12), reach
  timed out; return after down-right (1) timed out. Median reach 1.6 s, return 1.2 s. Clicks: 9 of the 10 CLENCH phases
  clicked, 4 false clicks. No live tuning.
- The misses are mostly in the first 8 trials (3 hit; speed toward the target 0.06, 40% within ±22.5°; trials 9-16: 7
  hit, 0.16, 69%). Replaying this run's EMG, the round-1 filter and its refit both do poorly on it (about 0.10 toward
  the target, 50-54%), while the same filters do well on the 16:20 EMG (67%), so the weak start is in this stretch of
  input rather than the filter.
