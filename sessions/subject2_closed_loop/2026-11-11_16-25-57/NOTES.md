# Session notes

- Subject: subject2, closed loop with the clench decoder
  `clench_subject2_2026-11-09_18-29-27_ft_2026-11-11_16-16-35.pt` (fine-tuned on `subject2/2026-11-11_16-16-35`;
  models are not in git), config `configs/center_out_closed_loop_clench_subject2.json`.
- Mapping: up = tongue out of the mouth, down = tongue to the back of the throat, right = tongue to the right cheek,
  left = tongue to the left cheek (as in docs/CLENCH_LAB_RUNBOOK.md).
- Stopped early (status "stopped", window closed), so kept by hand rather than with keep_session.py; files as recorded.
- 13 of 32 trials before the window was closed; 7 targets hit (3 also returned), 6 reaches timed out. Clicks: 7 of 7 CLENCH phases clicked (median 650 ms from the cue), 4 false clicks (1.3 per minute). From the session file and tools/summarize_clicks.py.
