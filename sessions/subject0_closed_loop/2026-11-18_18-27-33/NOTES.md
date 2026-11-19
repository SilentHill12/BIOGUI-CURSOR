# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, config
  `configs/center_out_8_closed_loop_clench_subject0_rms_ll.json` (gain 1, dead zone 0.1), decoder
  `clench_subject0_2026-11-17_8targets_d32_rms_ll_ft_2026-11-18_18-22-47.pt`, fine-tuned on the calibration
  `subject0/2026-11-18_18-22-47` (models are not in git).
- Mapping: as in `subject0/2026-11-18_18-22-47`.
- 24 of 32 targets hit, 14 returned (2026-11-17's closed loop: 28 and 27). Hits by target: right 4/4, up-right 3/4,
  up 4/4, up-left 4/4, left 2/4, down-left 3/4, down 1/4, down-right 3/4. Median reach 4.1 s, return 3.2 s.
- Clicks: 24 of 24 CLENCH phases clicked; 2 false clicks (move out, move back).
- Felt slow: the decoded speed was 0.18/s (median, move out) and the dead zone of 0.1 left the cursor about 0.08/s;
  the decoded speed while holding was as high (about 0.24/s), so a higher gain would also break holds. Moving left and
  moving down were weakest (decoded speed toward the goal about 0.01-0.06/s, against 0.26-0.30/s moving right).
  Lateral placement of the neckband seemed to matter; it was reseated after this session.
