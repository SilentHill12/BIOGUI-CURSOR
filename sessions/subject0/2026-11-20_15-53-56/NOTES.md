# Session notes

- Subject: subject0. Calibration (`configs/center_out_8_calibration_subject0_ll.json`): center_out_8, open loop, 16 trials
  (2 per direction) with the CLENCH cue. Kept and fine-tuned automatically by BIOGUI after streaming stopped.
- Mapping as in `subject0/2026-11-18_18-22-47`; neckband put on for the day before this calibration.
- Fine-tuned from it (each sets `decoder.fixedLevel` from this calibration; level 0.0480 at 200 ms windows, 0.0474 at 100 ms):
  - `clench_subject0_2026-11-17_8targets_level_ratios_ll.pt` (old model's CNN + line length, 27 inputs) into
    `..._ll_ft_2026-11-20_15-53-56.pt`, run in `subject0_closed_loop/2026-11-20_15-58-52` (A); its latent Kalman
    filter refitted on this calibration + A ran in `16-10-54` (C).
  - the fast decoder `clench_subject0_2026-11-20_8targets_ll_w100s25_cw.pt` (100 ms windows every 25 ms, current window
    only) into `..._w100s25_cw_ft_2026-11-20_15-53-56.pt`; check: as is 65 %, fine-tuned 86 % within +-22.5 deg, 16/16
    clicks; with its latent Kalman filter ran in `16-22-01` (B), refitted with B in `16-30-33` (D).
  - I-Ting's GRU `gru_clench_subject0_lead_pretrained.pt` into `gru_clench_subject0_lead_ft_2026-11-20_15-53-56.pt`
    (ran in `17-17-02` and `17-19-09`).
- From about 16:50 the subject's active channel pattern changed (likely fatigue / movement strategy), so later runs were
  recalibrated on `subject0/2026-11-20_17-26-25`.
