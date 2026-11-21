# Session notes

- Subject: subject0. Recalibration (`configs/center_out_8_calibration_subject0_old.json`): center_out_8, open loop,
  16 trials (2 per direction) with the CLENCH cue, after the subject's active EMG pattern had changed since the 15:53
  calibration (channel 15 down, 12-13 up; resting pattern about the same; likely fatigue or a changed movement strategy).
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved since the morning.
- Fixed level 0.0546 (0.0480 at 15:53). Fine-tuned from it:
  - the old model `clench_subject0_2026-11-17_8targets_level_ratios.pt` into `..._level_ratios_ft_2026-11-20_17-26-25.pt`
    (by BIOGUI): check, each block by a model tuned on the other: as is 75 %, fine-tuned 89 % within +-22.5 deg, 100 % of
    reach trials, 16/16 clicks, 0.35 false clicks/min. Ran the laptop-mouse sessions `subject0_closed_loop/2026-11-20_17-44-39`,
    `17-46-46`, `17-50-42`.
  - the line-length CNN `clench_subject0_2026-11-17_8targets_level_ratios_ll.pt` into `..._ll_ft_2026-11-20_17-26-25.pt`:
    as is 80 %, fine-tuned 90 % within +-22.5 deg, 16/16 clicks. Ran the mouse session `17-56-38`.
  - I-Ting's GRU into `gru_clench_subject0_lead_ft_2026-11-20_17-26-25.pt`, run in `17-34-52`.
