# Session notes

- Subject: subject0.
- GRU after the recalibration. Closed loop, config `configs/center_out_8_closed_loop_gru_subject0_today.json`
  (gain 1.0, dead zone 0.1, fixed level 0.0546). **Stopped after 23 trials** (window closed).
- Decoder: I-Ting's GRU (`gru_clench_subject0_lead_pretrained.pt`, branch GRU-clench, 14 inputs, 200/50 ms), fine-tuned on `subject0/2026-11-20_17-26-25` (16 trials, recalibration): `gru_clench_subject0_lead_ft_2026-11-20_17-26-25.pt`.
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved all day. Fixed level (`decoder.fixedLevel`) from the day's calibration, set by the fine-tune.
- 21 of 23 hit (trials 5, 23: reach timed out), 19 returned, 22 clicks. Per 8 trials: toward the target 0.20, 0.33, 0.18;
  within +-22.5 deg 44, 58, 64 %. No live tuning.
- This run's EMG replayed through the CNNs fine-tuned on the same calibration: moving out within 45 deg 83 % (old model),
  81 % (line-length CNN) vs the GRU's 73 %; speed toward the goal 0.33 / 0.29 vs 0.22. The GRU both pointed worse and
  was about a third slower (gain 1.0 too low for this fine-tune; about 1.4 would match the CNN).
