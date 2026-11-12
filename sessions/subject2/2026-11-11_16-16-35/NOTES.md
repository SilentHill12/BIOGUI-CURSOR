# Session notes

- Subject: subject2. Calibration (`configs/center_out_4_calibration_subject2.json`): center_out_4, open loop, 16
  trials (4 per direction) with the CLENCH cue. Kept and fine-tuned automatically by BIOGUI after streaming stopped.
- Mapping: up = tongue out of the mouth, down = tongue to the back of the throat, right = tongue to the right cheek,
  left = tongue to the left cheek (as in docs/CLENCH_LAB_RUNBOOK.md).
- Fine-tuned `clench_subject2_2026-11-09_18-29-27.pt` into `clench_subject2_2026-11-09_18-29-27_ft_2026-11-11_16-16-35.pt`
  (models are not in git), 150 epochs. Check (each 8-trial block scored by a model fine-tuned on the other):
  direction within ±45° / ±22.5°, reach trials, clicks:
  as is 78% / 64%, 88%, 15 of 16 clenches; re-standardized 71% / 53%, 81%, 14 of 16;
  fine-tuned 86% / 78%, 94%, 16 of 16, 0.34 false clicks per minute.
