# Session notes

- Subject: subject0.
- Free cursor driving the laptop's own mouse pointer (`systemMouse`, biogui/modules/center_out/system_mouse.py):
  task `free_cursor`, no targets; after the 15 s START screen the decoded velocity moves the Windows pointer (800 px/s at
  speed 1), clicks off (clenches only freeze the pointer). Esc or moving the real mouse hands it back, M takes it again. Every engage, release
  and click (screen position, blocked if on BIOGUI's windows) is in the session file's `systemMouseEvents`; the frame log
  has the on-screen cursor trace, the decoder log the decoded velocity per window.
- Decoder: the old model `clench_subject0_2026-11-17_8targets_level_ratios.pt` (`..._level_ratios_ft_2026-11-20_17-26-25.pt`), fine-tuned on `subject0/2026-11-20_17-26-25` (recalibration); gain 2.0, dead zone 0.1, fixed level
  0.0546, config `configs/free_cursor_old_mouse_subject0.json (gain 2, clicks off at the time)`.
- About 40 s of control; released by moving the real mouse. 3 clenches detected, no OS clicks (off).
