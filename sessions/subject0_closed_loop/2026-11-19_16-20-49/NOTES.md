# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_clench_subject0_rms_ll_fixed_level.json` (gain 2, dead zone 0.2), decoder
  `clench_subject0_2026-11-17_8targets_d32_rms_ll_ft_2026-11-18_18-56-20_ft_2026-11-19_15-45-33.pt` (as
  `subject0_closed_loop/2026-11-19_15-52-22`).
- **Fixed level:** `decoder.fixedLevel` 0.0504 (raw RMS), the median running level over the calibration's trial
  windows (`subject0/2026-11-19_15-45-33`, `tools/calibration_level.py`). The level stays there instead of following
  the 30 s running average; the session file records it as `decoder.features.fixed_level`.
- Recorded into `Data/subject0` (file names `cursor_subject0_*`), kept here by hand.
- Mapping: as in `subject0/2026-11-18_18-22-47`; neckband not moved since the calibration.
- 30 of 32 targets hit, 24 returned. Misses: up-right twice (trials 7, 10, reach timed out). Returns timed out after
  down-right (2), down-left (5, 15), right (8, 26), left (20). Median reach 2.0 s, return 2.7 s (15:52: 1.7 s, 3.9 s).
- Clicks: 29 of the 30 CLENCH phases clicked, 4 false clicks.
- Speed stays level: decoded speed toward the target while moving out, per 8 trials 0.17, 0.17, 0.21, 0.22 (15:52 with
  the running level: 0.36, 0.15, 0.22, 0.19). Still slower than the old model at half the gain (`16-30-25`), so the
  d32 model's low speed is not the running level.
