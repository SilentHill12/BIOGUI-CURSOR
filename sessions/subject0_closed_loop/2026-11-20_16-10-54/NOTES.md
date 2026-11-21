# Session notes

- Subject: subject0.
- Run C. Closed loop, 32 trials, config `configs/center_out_8_closed_loop_ll_lkf_subject0.json`
  (gain 1.15, dead zone 0.09, Kalman memory 0.1 s, process scale 1.0, fixed level 0.0480).
- Decoder: the line-length CNN of `2026-11-20_15-58-52` with a latent Kalman filter on its hidden layer, fitted on
  `subject0/2026-11-20_15-53-56` (16 trials) plus run A (ReFIT labels, `tools/train_latent_kalman.py --drop-slow 3`: 14 of A's 64 segments over 3 s left out):
  `..._ll_ft_2026-11-20_15-53-56_lkf_refit_15-58-52.pt`. Gain raised for the filter's ~13 % lower speed on A's EMG.
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved all day. Fixed level (`decoder.fixedLevel`) from the day's calibration, set by the fine-tune.
- 32 of 32 hit, 32 returned, 32 CLENCH phases clicked, none outside. Median reach 2.1 s, return 2.6 s (12 returns
  over 4 s, A: 3). No live tuning. Per 8 trials: toward the target 0.29, 0.28, 0.31, 0.30; within +-22.5 deg 59, 73, 74, 78 %.
