# Session notes

- Subject: subject0, random pursuit (first run of the task), config `configs/random_pursuit_subject0.json`, preset
  `presets/pursuit_subject0.json`. Closed loop: 24 targets, one at a time at a random spot in the disc of radius 0.7,
  at least 0.4 from the cursor; reached straight from wherever the cursor is (no return to the centre), held 0.5 s,
  then selected by a jaw-clench click within 3 s of the CLENCH cue; reach timeout 8 s. Each target's position is in
  the session file's `trials` (`target_x/y`, `start_x/y`) and the frame log; target number 0 in triggers.
- Decoder: `clench_subject0_2026-11-17_8targets_level_ratios_ft_2026-11-18_18-56-20.pt` (gain 1, dead zone 0.1), as
  in `subject0_closed_loop/2026-11-18_19-16-11` (models are not in git).
- The task code (`biogui/modules/center_out/pursuit.py`) and the scorer (`tools/score_pursuit.py`) were not yet
  committed when this session was pushed.
- 22 of 24 targets hit, all 22 clicked (median 578 ms after the cue), no false clicks over 2.2 min. Median reach
  4.0 s, path efficiency 0.88 (straight distance to the tolerance circle over the path taken), Fitts throughput
  0.46 bits/s. The two misses (trials 2 and 10) were the longest reaches, rightward from the far left (distance 1.23
  and 1.07), which the cursor's speed could not cover in 8 s.
