# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_clench_subject0_fixed_level.json` (gain 1, dead zone 0.1), decoder
  `clench_subject0_2026-11-17_8targets_level_ratios_ft_2026-11-19_15-45-33.pt`: the 2026-11-17 model (channel ratios
  and loudness, open loop only), fine-tuned on today's calibration `subject0/2026-11-19_15-45-33` (check in that
  session's notes: 88% within ±22.5°, 91% reach trials).
- **Fixed level:** `decoder.fixedLevel` 0.0504 (raw RMS), the calibration's median running level
  (`tools/calibration_level.py`), as in `subject0_closed_loop/2026-11-19_16-20-49`.
- Recorded into `Data/subject0` (file names `cursor_subject0_*`), kept here by hand.
- Mapping: as in `subject0/2026-11-18_18-22-47`; neckband not moved since the calibration.
- 32 of 32 targets hit, 32 returned: the best closed loop so far (previous best `subject0_closed_loop/2026-11-18_19-16-11`,
  same model with the running level, 31 and 29).
- Clicks: all 32 CLENCH phases clicked, 1 false click.
- Decoded speed toward the target while moving out, per 8 trials: 0.24, 0.34, 0.36, 0.28; median reach per 8 trials
  2.2, 2.3, 2.1, 2.9 s.
