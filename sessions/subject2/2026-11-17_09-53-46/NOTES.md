# Session notes

- Subject: subject2. Calibration (`configs/center_out_4_calibration_subject2.json`): center_out_4, open loop, 16
  trials (4 per direction) with the CLENCH cue. Kept and fine-tuned automatically by BIOGUI after streaming stopped.
- Mapping: up = tongue out of the mouth, down = tongue to the back of the throat, right = tongue to the right cheek,
  left = tongue to the left cheek (as in docs/CLENCH_LAB_RUNBOOK.md).
- Fine-tuned `clench_subject2_2026-11-09_18-29-27.pt` into `clench_subject2_2026-11-09_18-29-27_ft_2026-11-17_09-53-46.pt`
  (models are not in git), 150 epochs. Check (each 8-trial block scored by a model fine-tuned on the other):
  direction within ±45° / ±22.5°, reach trials, clicks:
  as is 76% / 62%, 69%, 14 of 16 clenches; re-standardized 52% / 38%, 50%, 14 of 16;
  fine-tuned 79% / 65%, 81%, 15 of 16, 1.0 false clicks per minute.
- Four earlier calibration runs that morning (09:46 to 09:53) were stopped by closing the window and are not kept.
