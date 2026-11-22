# Session notes

- Subject: subject0.
- Run B. Closed loop, 32 trials, config `configs/center_out_8_closed_loop_fast_lkf_subject0.json`
  (gain 1.0, dead zone 0.1, Kalman memory 0.2 s, process scale 1.0, fixed level 0.0474).
- Decoder: the fast decoder `clench_subject0_2026-11-20_8targets_ll_w100s25_cw.pt` (100 ms windows every 25 ms, current window only, line length; analysis/latency_search.py), fine-tuned on `subject0/2026-11-20_15-53-56` (16 trials), with a latent Kalman filter fitted on that calibration
  (`..._w100s25_cw_ft_2026-11-20_15-53-56_lkf.pt`). Clicks from its own current-window clench output.
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved all day. Fixed level (`decoder.fixedLevel`) from the day's calibration, set by the fine-tune.
- 32 of 32 hit, 32 returned, 32 CLENCH phases clicked, none outside. Median reach 2.0 s, return 2.0 s (2 returns
  over 4 s). No live tuning. Per 8 trials: toward the target 0.36, 0.30, 0.40, 0.40; within +-22.5 deg 65, 53, 73, 70 %.
