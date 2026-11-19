# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_clench_subject0.json` (gain 1, dead zone 0.1), decoder
  `clench_subject0_2026-11-17_8targets_level_ratios_ft_2026-11-18_18-56-20.pt`: the 2026-11-17 model (channel
  ratios and loudness, trained on `subject0/2026-11-17_16-07-15` and both 11-08 sessions, open loop only), fine-tuned
  on the same 32-trial calibration as `subject0_closed_loop/2026-11-18_19-03-36` (`subject0/2026-11-18_18-56-20`;
  models are not in git). Fine-tune check: within ±45°, ±22.5°, reach trials: 93%, 85%, 94%; clicks 32 of 32,
  0.17 false per minute.
- Mapping: as in `subject0/2026-11-18_18-22-47`.
- 31 of 32 targets hit, 29 returned (19:03 with dvaish's d32 RMS+LL model on the same calibration: 28 and 21).
  Misses: down (trial 32, reach timed out); returns timed out after left (trial 20) and up (trial 30). Median reach
  2.7 s, return 3.1 s (19:03: 4.1 s, 4.6 s).
- Clicks: all 31 CLENCH phases clicked (one clicked twice), no false clicks.
- Faster than 19:03: decoded speed toward the goal 0.24/s moving out (19:03: 0.19). Replaying both sessions' EMG
  through both fine-tuned models, the d32 RMS+LL model gives 15-30% less speed on the same EMG in closed loop, though
  not on the open-loop calibration's held-out blocks. Unlike this model, it was trained with a closed-loop session's
  intended-velocity labels (at that run's decoder speed, zero in holds) and has a 6 s receptive field (this one about
  0.75 s); which of these slows it is not tested.
