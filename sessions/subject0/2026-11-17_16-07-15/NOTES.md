# Session notes

- Subject: subject0. Task `configs/center_out_8_clench.json`: center_out_8 (8 targets, counterclockwise from right:
  right, up-right, up, up-left, left, down-left, down, down-right), open loop, 64 trials (8 per target), CLENCH cue
  after each target hold, no idle trials. The file names say `subject0_closed_loop` only because the save path
  pointed there; it is an open-loop session.
- Mapping: left and right as in `subject0/2026-10-29_14-51-18`; down is the motion that was up on 10-29; up is the
  motion first recorded on 2026-11-08 (as in `subject0/2026-11-08_16-35-47`). Diagonals lie between these.
- Headset gaps: 1.2 s missing in 28 short gaps; 2.5 s of phases left out of training. Channels 6 and 7 dead
  (dropped as usual, with 2).
- Diagonal test (`analysis/diagonal_test.py`, each block held out, plus both 11-08 sessions in training): trained on
  all 8 directions, diagonals 67% of move-out windows within ±22.5°, 26 of 31 reach trials right; trained with
  movement labels on the cardinals only, diagonals 17%, 6 of 31. Cardinals 82% either way.
- Trained `clench_subject0_2026-11-17_8targets_level_ratios.pt` on this session plus both 11-08 sessions (models are
  not in git): clicks 64 of 64, 0.09 false per minute, 94% of moving windows within ±45° (held-out blocks).
