# Session notes

- Subject: subject0.
- GRU, first try. Closed loop, config `configs/center_out_8_closed_loop_gru_subject0_today.json` (gain 1.0, dead zone 0.1,
  fixed level 0.0480). **Stopped after 3 trials** (window closed).
- Decoder: I-Ting's GRU (`gru_clench_subject0_lead_pretrained.pt`, branch GRU-clench, 14 inputs, 200/50 ms), fine-tuned on `subject0/2026-11-20_15-53-56` (16 trials): `gru_clench_subject0_lead_ft_2026-11-20_15-53-56.pt`.
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved all day. Fixed level (`decoder.fixedLevel`) from the day's calibration, set by the fine-tune.
- 2 of 3 hit (trial 2: return timed out), 3 clicks. First reach 96 % within 45 deg, then 63, 72, 48, 37, 95, 17 % for
  the following segments.
- Between 16:36 and 16:52 the active channel pattern changed (channel 15 down, 12-13 up, rest pattern about the same; median frequency of channels 14-15 10-25 % lower): likely fatigue or a changed movement strategy. The decoders fine-tuned on the 15:53 calibration decode this run's EMG poorly too (the line-length CNN of `2026-11-20_15-58-52` replayed on it: 26-39 % within 45 deg on several segments), so this run does not measure the GRU. Recalibrated at 17:26.
