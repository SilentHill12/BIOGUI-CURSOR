# Session notes

- Subject: subject0.
- GRU, second try. Same config and decoder as `2026-11-20_17-17-02` (gain 1.0, dead zone 0.1, fixed level 0.0480).
  **Stopped after 12 trials** (window closed).
- Decoder: I-Ting's GRU (`gru_clench_subject0_lead_pretrained.pt`, branch GRU-clench, 14 inputs, 200/50 ms), fine-tuned on `subject0/2026-11-20_15-53-56` (16 trials).
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved all day. Fixed level (`decoder.fixedLevel`) from the day's calibration, set by the fine-tune.
- 12 of 12 targets hit, 8 returned (returns after trials 2, 4, 5, 12 timed out), 12 clicks. Trials 1-8: median reach 2.2 s,
  toward the target 0.32, 72 % within +-22.5 deg; trials 9-12: 4.5 s, 0.17, 53 %.
- Between 16:36 and 16:52 the active channel pattern changed (channel 15 down, 12-13 up, rest pattern about the same; median frequency of channels 14-15 10-25 % lower): likely fatigue or a changed movement strategy. The decoders fine-tuned on the 15:53 calibration decode this run's EMG poorly too (the line-length CNN of `2026-11-20_15-58-52` replayed on it: 26-39 % within 45 deg on several segments), so this run does not measure the GRU. Recalibrated at 17:26.
