# Session notes

- Subject: subject0. Calibration (`configs/center_out_8_calibration_subject0.json`): center_out_8, open loop, 16
  trials (2 per direction) with the CLENCH cue. Kept and fine-tuned automatically by BIOGUI after streaming stopped.
- Mapping: left and right as in `subject0/2026-10-29_14-51-18`; down is the motion that was up on 10-29; up is the
  motion first recorded on 2026-11-08. Diagonals lie between these.
- No headset gaps.
- Fine-tuned `clench_subject0_2026-11-17_8targets_d32_rms_ll.pt` (dvaish's model: 32-filter CNN, channel ratios,
  loudness and line length as inputs, trained on `subject0/2026-11-17_16-07-15`, both 11-08 sessions,
  `subject0/2026-11-17_15-08-37` and `subject0_closed_loop/2026-11-17_15-44-42`) into
  `..._ft_2026-11-18_18-22-47.pt` (models are not in git), the model of `subject0_closed_loop/2026-11-18_18-27-33`.
  Check (each 8-trial block scored by a model tuned on the other): within ±45°, ±22.5°, reach trials, clicks:
  as is 71%, 45%, 50%, 16 of 16; re-standardized 93%, 65%, 69%, 16 of 16; fine-tuned 96%, 92%, 100%, 16 of 16;
  0 false clicks in all three.
- The neckband was reseated after `subject0_closed_loop/2026-11-18_18-27-33`, so later sessions that day have a
  different placement.
