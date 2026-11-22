# Session notes

- Subject: subject0.
- Run A. Closed loop, center_out_8 with CLENCH, 32 trials, config `configs/center_out_8_closed_loop_clench_subject0_ll.json`
  (gain 1.0, dead zone 0.1, fixed level 0.0480).
- Decoder: `clench_subject0_2026-11-17_8targets_level_ratios_ll.pt` (old model's CNN + line length, 27 inputs, 200/50 ms), fine-tuned on `subject0/2026-11-20_15-53-56` (16 trials): `..._level_ratios_ll_ft_2026-11-20_15-53-56.pt`. No Kalman filter.
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved all day. Fixed level (`decoder.fixedLevel`) from the day's calibration, set by the fine-tune.
- 32 of 32 targets hit, 32 returned, 32 CLENCH phases clicked, no false clicks. Median reach 2.1 s, return 2.3 s.
  No live tuning. Per 8 trials, moving out: speed toward the target 0.32, 0.37, 0.39, 0.39; within +-22.5 deg 69, 71, 83, 79 %.
- The subject reports a few wrong tongue motions; ReFIT refits from this run (C) leave out reaches/returns over 3 s.
