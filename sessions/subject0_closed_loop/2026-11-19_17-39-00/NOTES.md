# Session notes

- Subject: subject0, closed loop, center_out_8 (8 targets) with the CLENCH cue, **16 trials**, config
  `configs/center_out_8_closed_loop_latent_kalman_d32_subject0_refit.json` (gain 2.4, dead zone 0.16).
- Decoder: latent Kalman filter on dvaish's d32 RMS+LL model, **refitted (ReFIT)**:
  `clench_subject0_2026-11-17_8targets_d32_rms_ll_ft_2026-11-18_18-56-20_ft_2026-11-19_15-45-33_lkf_refit_17-31-21.pt`,
  the same CNN with the Kalman matrices fitted on `subject0/2026-11-19_15-45-33` plus the d32 closed loops
  `2026-11-19_15-52-22`, `16-20-49` and `17-31-21` (ReFIT labels), level fixed at 0.0504. Held-out: 78% within ±22.5°
  (its CNN 77%), speed when the label is 0: 0.007 (CNN 0.013). The 16-trial run added little data (about 3,500 of
  25,000 windows): on the same EMG the refit decodes the same speed and direction as the round-1 filter, so gain and
  dead zone were kept. Kalman memory 0.1 s, process scale 1.0.
- Fixed level `decoder.fixedLevel` 0.0504. Mapping as in `subject0/2026-11-18_18-22-47`; neckband not moved.
- Round 2 of the ReFIT loop (round 1: `2026-11-19_17-31-21`).
- 15 of 16 targets hit, 13 returned. Miss: right (trial 4, reach timed out); returns after left (1, 14) timed out.
  Median reach 1.6 s, return 1.8 s. Clicks: 14 of the 15 CLENCH phases clicked, 4 false clicks (as in round 1). No live
  tuning.
- Per 8 trials, moving out: speed toward the target 0.15, 0.28; within ±22.5° 66%, 79% (round 1: 0.06, 0.16; 40%, 69%).
  Since the refitted filter is nearly the same as round 1's, most of the improvement is likely the subject settling in
  with this decoder rather than the refit.
