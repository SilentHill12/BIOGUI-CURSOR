# Kept center-out sessions

One folder per session: `sessions/<subject>/<stamp>/`, where `<stamp>` is the task's start time. Each holds, unchanged:

- `*_cursor_session_<stamp>.json`: config, seed, target order, planned and observed start of every phase;
- `*_cursor_log_<stamp>.csv`: one row per display frame (cursor, target, phase, trigger);
- `*_<stop time>.bio`: the BIOGUI recording (EMG and trigger channel).

Only sessions that ran to the end (`"status": "finished"`) with a non-empty recording are kept. Add one with
`python tools/keep_session.py Data/<...>_cursor_session_<stamp>.json --subject <ID>`; see
[docs/CENTER_OUT.md](../docs/CENTER_OUT.md).
