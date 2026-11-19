# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_clench_subject0_rms_ll.json` (gain 1, dead zone 0.1), decoder
  `clench_subject0_2026-11-17_8targets_d32_rms_ll_ft_2026-11-18_18-56-20.pt`, fine-tuned on the 32-trial calibration
  `subject0/2026-11-18_18-56-20` after the neckband was reseated (models are not in git).
- Mapping: as in `subject0/2026-11-18_18-22-47`.
- 28 of 32 targets hit, 21 returned (18:27 before the reseat: 24 and 14). Hits by target: all 4 of 4 except left 3/4
  and down 1/4. Returns from up 0 of 4. Median reach 4.1 s, return 4.6 s.
- Clicks: 27 of 28 CLENCH phases clicked, no false clicks.
- Decoded direction within 45° of the goal: 84% moving out, 72% moving back (18:27: 68%, 56%). Moving left recovered
  (0.19/s toward the target, from 0.06); moving down stays weakest (0.11/s out to down, 0.06/s back from up). Still
  slow: decoded speed about 0.2/s, as high while holding as while moving, so the dead zone leaves the cursor
  about 0.1/s.
