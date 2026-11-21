# Session notes

- Subject: subject0.
- Run D. Closed loop, 32 trials, config `configs/center_out_8_closed_loop_fast_lkf_refit_subject0.json`
  (gain 1.15, dead zone 0.09, Kalman memory 0.2 s, process scale 1.0, fixed level 0.0474).
- Decoder: the fast decoder of `2026-11-20_16-22-01` with its Kalman filter refitted on `subject0/2026-11-20_15-53-56` (16 trials) plus run B (ReFIT
  labels, `--drop-slow 3`: 11 of 64 segments left out): `..._w100s25_cw_ft_2026-11-20_15-53-56_lkf_refit_16-22-01.pt`.
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved all day. Fixed level (`decoder.fixedLevel`) from the day's calibration, set by the fine-tune.
- 32 of 32 hit, 32 returned, 32 CLENCH phases clicked, none outside. Median reach 1.9 s, return 1.6 s (1 return
  over 4 s): the fastest run of the day (run last of the four, so partly the subject settling in). No live tuning.
  Per 8 trials: toward the target 0.38, 0.35, 0.35, 0.32; within +-22.5 deg 77, 66, 69, 65 %.
- The cursor was judged jittery; Kalman settings were then tuned on the free cursor (not uploaded).
