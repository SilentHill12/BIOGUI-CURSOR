# Session notes

- Subject: subject2, closed loop with the clench decoder
  `clench_subject2_2026-11-09_18-29-27_ft_2026-11-17_09-53-46.pt` (fine-tuned on `subject2/2026-11-17_09-53-46`;
  models are not in git), config `configs/center_out_closed_loop_clench_subject2.json`.
- Mapping: up = tongue out of the mouth, down = tongue to the back of the throat, right = tongue to the right cheek,
  left = tongue to the left cheek (as in docs/CLENCH_LAB_RUNBOOK.md).
- Stopped early (status "stopped", window closed), so kept by hand rather than with keep_session.py; files as recorded.
- 17 of 32 trials before the window was closed; 12 targets hit (5 also returned to the centre), 5 reaches timed out.
  Clicks: 12 of 12 CLENCH phases clicked (median 531 ms from the cue), 3 false clicks (0.7 per minute; 2 in move
  out, 1 in move back). From the session file and tools/summarize_clicks.py.
- A later closed-loop run that morning (10:02, 7 trials, all reaches timed out) is not kept.
