# Copied from

This folder started as a copy of the live BIOGUI at `C:\Users\MullerLab\Documents\biogui`.

- Commit: `dfe98107ec6fc90d402fdaa9cb4ebc3ca5f9b61e` (`dfe9810`, "Teleprompter and GAPWatch updates; keep lab data out
  of git"), branch `speech`, copied on 2026-10-23.
- The working tree was clean at that commit. The changes to `biogui/modules/teleprompter.py` and
  `interfaces/interface_gapwatch.py` that HANDOFF.md describes as uncommitted were committed in `dfe9810`, so this copy
  is exactly that commit.
- Copied with `git archive dfe9810` (tracked files only): `biogui/`, `interfaces/`, `utils/`, `main.py`,
  `requirements.txt`, `LICENSE`, `README.md`, `.gitignore`.
- Left out: recordings and prompt files (`Data/`, `Cursor_Data/`, `GapWatchData/`, `Open_Data_Collection*/`,
  `acquisitions/`, `streaming_test/`), notebooks, `.zip`s, `forward_proc.py`, the untracked `teleprompter_backup*.py`
  files and `biogui/controllers/adapted(outdated)/`.

The first commit in this repository is that plain copy, so `git diff <first commit>` shows every change made here.
