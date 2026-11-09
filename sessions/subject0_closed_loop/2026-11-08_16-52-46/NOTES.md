# Session notes

- Subject: subject0, closed loop. The file names say `test` only because the recording preset's save path pointed
  at `Data/closed_loop_test`; the files are kept exactly as recorded.
- Task: center_out_4, 32 trials, decoder `models/cnn_subject0_2026-11-08_16-16-10.pt` (CNN trained on
  `subject0/2026-11-08_16-16-10`; not in git), gain 1, dead zone 0.1, smoothing 1, hold tolerance 0.12, timeout 8 s.
- Outcomes as recorded: 30 `timeout_return`, 2 `timeout_reach`, so 0 counted as hits at the time. The subject did not
  attempt returns. Counted the newer way (target reached and held vs back to the centre), 30 of 32 targets were hit,
  0 returns.
- `test_cursor_decoder_*.csv` has the decoder's raw output per window.
