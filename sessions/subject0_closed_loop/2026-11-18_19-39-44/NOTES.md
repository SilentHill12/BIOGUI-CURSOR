# Session notes

- Subject: subject0, random pursuit, second run. Same as `subject0_closed_loop/2026-11-18_19-32-14` (config
  `configs/random_pursuit_subject0.json`, decoder
  `clench_subject0_2026-11-17_8targets_level_ratios_ft_2026-11-18_18-56-20.pt`, gain 1, dead zone 0.1), except a
  larger task window (`windowSize` 1200 px instead of 700; targets and distances scale with the window) and a reach
  timeout of 60 s instead of 8 s (effectively none).
- 24 of 24 targets hit, all clicked (median 518 ms after the cue); 1 false click (trial 18, while reaching), 0.26 per
  minute over 3.9 min. Median reach 7.4 s (8 reaches over 10 s), path efficiency 0.84, Fitts throughput 0.27 bits/s.
- Slower than 19:32: median distance per reach time 0.11/s (19:32: 0.15/s), partly longer reaches by chance (median
  distance 0.80 against 0.64), mostly a slower decoder: decoded speed toward the target while reaching 0.10/s
  (19:32: 0.18/s), while the decoded speed during holds rose to 0.27/s (0.24). Both runs slowed from their first
  half to their second (19:32: 0.19 to 0.13/s; 19:39: 0.13 to 0.09/s): fatigue or drift about 45 min after the
  18:56 calibration.
