# Session notes

- Subject: subject2, closed loop with the clench decoder
  `clench_subject2_2026-11-09_18-29-27_ft_2026-11-11_16-16-35.pt` (fine-tuned on `subject2/2026-11-11_16-16-35`;
  models are not in git), config `configs/center_out_closed_loop_clench_subject2.json`.
- Mapping: up = tongue out of the mouth, down = tongue to the back of the throat, right = tongue to the right cheek,
  left = tongue to the left cheek (as in docs/CLENCH_LAB_RUNBOOK.md).
- Stopped early (status "stopped", window closed), so kept by hand rather than with keep_session.py; files as recorded.
- 10 of 32 trials before the window was closed; 9 targets hit (7 also returned to the centre), 1 reach timed out. Clicks: 9 of 9 CLENCH phases clicked (median 711 ms from the cue), 8 false clicks (3.2 per minute; 5 in move out, 2 in move back, 1 in rest). From the session file and tools/summarize_clicks.py.
