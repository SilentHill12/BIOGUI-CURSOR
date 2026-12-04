"""
Replay of a live random-target run as it looked on screen (subject0, 2026-11-18 19:32, trials 4-7: four
consecutive reaches, all hit and clicked).

    .venv/bin/python final_presentation/scripts/pursuit_video.py [--trials 4 7] [--fps 30]

Every frame is drawn by the task's own widget (biogui/modules/center_out/widget.py) from the logged
cursor position, target and phase of the nearest display frame (cursor log, ~60 Hz), and the decoder's
logged clench state and clicks (decoder CSV): the ring while a clench is detected, the white flash on a
click. Real time; the trial counter and hits are as they were on screen.

Writes figures/pursuit_replay.gif (Pillow; no ffmpeg needed), figures/pursuit_replay_first.png and
pursuit_replay_clench.png (the first CLENCH cue in the clip).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "1.2")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

RUN = S.REPO / "sessions" / "subject0_closed_loop" / "2026-11-18_19-32-14"
SIDE = 700  # the real floating window (config windowSize); x1.2 scale -> 840 px


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, nargs=2, default=[4, 7])
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()

    for pkg in ("biogui", "biogui.modules", "biogui.modules.center_out"):
        m = types.ModuleType(pkg)
        m.__path__ = [str(S.REPO.joinpath(*pkg.split(".")))]
        sys.modules[pkg] = m
    from PySide6.QtWidgets import QApplication

    from biogui.modules.center_out import state_machine as sm
    from biogui.modules.center_out import widget as W

    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    s = json.load(open(glob.glob(str(RUN / "*_session_*.json"))[0]))
    cfg = s["config"]
    log = list(csv.DictReader(open(glob.glob(str(RUN / "*_cursor_log_*.csv"))[0])))
    dec = list(csv.DictReader(open(glob.glob(str(RUN / "*_decoder_*.csv"))[0])))
    lt = np.array([float(r["t_perf"]) for r in log])
    dt = np.array([float(r["t_perf"]) for r in dec])
    engaged = np.array([int(r["clench_engaged"]) for r in dec])
    clickT = dt[np.array([int(r["click"]) for r in dec]) == 1]

    first, last = a.trials
    inRange = [i for i, r in enumerate(log) if r["segment"] == "trial" and first <= int(r["trial"]) <= last]
    t0, t1 = lt[inRange[0]], lt[inRange[-1]]
    hitsBefore = {t["trial"]: sum(x["target_hit"] for x in s["trials"] if x["trial"] < t["trial"]) for t in s["trials"]}

    now = {"t": t0 - 10}  # no flash left over from before the clip
    W.time = types.SimpleNamespace(monotonic=lambda: now["t"])  # click flash runs on replay time
    w = W.CenterOutWidget(cfg, {})
    w.resize(SIDE, SIDE)
    frames, stills = [], []
    for t in np.arange(t0, t1 + 0.6, 1 / a.fps):  # a little past the last click so its flash shows
        now["t"] = t
        r = log[min(int(np.searchsorted(lt, t)), len(log) - 1)]
        trial, phase = int(r["trial"]), int(r["phase"])
        if r["segment"] != "trial":
            continue
        tx, ty = float(r["target_x"]), float(r["target_y"])
        st = sm.TaskState(segment=None, kind="trial", trial=trial, target=0, phase=phase,
                          trigger=sm.trialTrigger(trial, 0, phase), targetLit=True, target_x=tx, target_y=ty,
                          planned_x=tx, planned_y=ty, hits=hitsBefore.get(trial, 0))
        w.setFrame(st, (float(r["cursor_x"]), float(r["cursor_y"])))
        k = max(int(np.searchsorted(dt, t, side="right")) - 1, 0)
        justClicked = bool(np.any((clickT > max(t - 1 / a.fps, t0)) & (clickT <= t)))
        w.setClench(bool(engaged[k]), int((clickT <= t).sum()), justClicked)
        img = w.grab().toImage()
        img.setDevicePixelRatio(1)
        frames.append(qimageToPil(img))
        if phase == 7 and not stills:
            stills.append(frames[-1])
    S.FIG.mkdir(parents=True, exist_ok=True)
    frames[0].save(S.FIG / "pursuit_replay_first.png")
    stills[0].save(S.FIG / "pursuit_replay_clench.png")
    pal = [f.convert("P", palette=1, colors=64) for f in frames]  # adaptive palette, small file
    pal[0].save(S.FIG / "pursuit_replay.gif", save_all=True, append_images=pal[1:], duration=int(1000 / a.fps),
                loop=0, optimize=True)
    size = (S.FIG / "pursuit_replay.gif").stat().st_size / 1e6
    print(f"wrote figures/pursuit_replay.gif: {len(frames)} frames, {len(frames) / a.fps:.1f} s, {size:.1f} MB")


def qimageToPil(img):
    from PIL import Image
    from PySide6.QtGui import QImage

    img = img.convertToFormat(QImage.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    arr = np.frombuffer(img.constBits(), np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    return Image.fromarray(arr.copy())


if __name__ == "__main__":
    main()
