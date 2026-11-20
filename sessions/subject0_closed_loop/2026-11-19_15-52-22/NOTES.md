# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_clench_subject0_rms_ll.json` (gain 2, dead zone 0.2), decoder
  `clench_subject0_2026-11-17_8targets_d32_rms_ll_ft_2026-11-18_18-56-20_ft_2026-11-19_15-45-33.pt` (dvaish's d32
  RMS+LL model, fine-tuned on `subject0/2026-11-18_18-56-20`, then on today's calibration `subject0/2026-11-19_15-45-33`).
  Usual 30 s running level.
- Recorded into `Data/subject0` (file names `cursor_subject0_*`), kept here by hand.
- Mapping: as in `subject0/2026-11-18_18-22-47`; neckband not moved since the calibration.
- 29 of 32 targets hit, 24 returned. Misses: left three times (trials 11, 20, 27, reach timed out). Returns timed out
  after down (1, 13), up-left (14), up-right (25), right (30). Median reach 1.7 s, return 3.9 s.
- Clicks: 28 of the 29 CLENCH phases clicked, no false clicks.
- Speed sinks over the run: decoded speed toward the target while moving out, per 8 trials 0.36, 0.15, 0.22, 0.19.
  The first trials are fast because the running level starts at the resting level of the START screen; it then climbs
  (0.02 to 0.07-0.09 raw RMS, the calibration's was 0.05) and the loudness input falls. This run is the "before" of
  the fixed-level runs `subject0_closed_loop/2026-11-19_16-20-49` (same model) and `16-30-25` (old model).
