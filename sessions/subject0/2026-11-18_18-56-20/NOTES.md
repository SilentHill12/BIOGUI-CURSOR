# Session notes

- Subject: subject0. Calibration (`configs/center_out_8_calibration_subject0.json`, raised to 32 trials): center_out_8,
  open loop, 32 trials (4 per direction) with the CLENCH cue. Kept and fine-tuned automatically by BIOGUI after
  streaming stopped.
- Neckband reseated after `subject0_closed_loop/2026-11-18_18-27-33`, before this calibration. An attempt at 18:42
  was stopped early and is not kept.
- Mapping: as in `subject0/2026-11-18_18-22-47`.
- No headset gaps.
- Fine-tuned `clench_subject0_2026-11-17_8targets_d32_rms_ll.pt` into `..._ft_2026-11-18_18-56-20.pt` (models are
  not in git), the model of `subject0_closed_loop/2026-11-18_19-03-36`. Check (each block of 8 scored by a model
  tuned on the other three): within ±45°, ±22.5°, reach trials, clicks: as is 82%, 51%, 47%, 32 of 32; re-standardized
  91%, 62%, 62%, 32 of 32; fine-tuned 95%, 90%, 94%, 32 of 32; 0 false clicks in all three.
- Cardinals-only fine-tuning test (same held-out blocks; move-out windows within ±22.5°, cardinals / diagonals,
  reach trials right): all 24 training trials 72% / 80%, 30 of 32; cardinal trials only (12) 75% / 42%, 25 of 32;
  12 trials with all 8 directions 71% / 76%, 29 of 32. Fine-tuning without the diagonals loses them.
