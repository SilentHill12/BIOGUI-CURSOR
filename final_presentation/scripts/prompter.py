"""
Screenshots of the data-collection prompter (center-out task), drawn by the task's own widget
(biogui/modules/center_out/widget.py) offscreen, with the subject0 calibration config
(configs/center_out_8_calibration_subject0_ll.json).

    .venv/bin/python final_presentation/scripts/prompter.py [--dark]

White background by default (outline grays darkened to match); --dark keeps the real prompter's look.

Writes figures/prompter_rest.png (target lit, cursor still at the centre, arrow to the target),
prompter_target.png (cursor on the lit target), prompter_clench.png (the CLENCH cue) and
prompter_return.png (cursor on its way back, arrow to the centre), plus prompter_strip.png with all four.
The arrows are added for the slides; the real prompter does not draw them.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "2")  # render at 2x for slides

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))

CONFIG = S.REPO / "configs" / "center_out_8_calibration_subject0_ll.json"
TARGET = 2  # 45 deg, up and to the right
TRIAL = 5
SIDE = 700  # the floating window's default size
DARK = "--dark" in sys.argv  # the real prompter's dark background (default: white, for slides)


def main() -> None:
    from PySide6.QtWidgets import QApplication

    # stub the packages (their __init__ pulls in the whole controller) so the modules import alone
    import types

    for pkg in ("biogui", "biogui.modules", "biogui.modules.center_out"):
        m = types.ModuleType(pkg)
        m.__path__ = [str(S.REPO.joinpath(*pkg.split(".")))]
        sys.modules[pkg] = m
    from biogui.modules.center_out import schedule as sched
    from biogui.modules.center_out import state_machine as sm
    from biogui.modules.center_out import widget as W

    app = QApplication.instance() or QApplication(sys.argv)
    if not DARK:  # white background for the slides; the filled target / cursor / CLENCH colors stay as on screen
        from PySide6.QtGui import QColor

        W.BACKGROUND = QColor("#ffffff")
        W.OUTLINE = QColor(150, 150, 158)
        W.CENTER = QColor(70, 70, 78)
        W.TEXT_DIM = QColor(110, 110, 118)
    cfg = json.loads(CONFIG.read_text())
    targets = {k: sched.targetPosition(k, cfg["nTargets"], cfg["radius"]) for k in range(1, cfg["nTargets"] + 1)}
    tx, ty = targets[TARGET]

    def state(phase, lit):
        return sm.TaskState(segment=None, kind="trial", trial=TRIAL, target=TARGET, phase=phase,
                            trigger=sm.trialTrigger(TRIAL, TARGET, phase), targetLit=lit,
                            target_x=tx, target_y=ty, planned_x=0.0, planned_y=0.0)

    # (state, cursor, arrow from -> to in workspace units or None). The arrows are added for the slide;
    # the real prompter has none.
    back = 0.3  # how far the cursor has come back from the target in the return frame
    rx, ry = (1 - back) * tx, (1 - back) * ty
    shots = {"prompter_rest": (state(sm.CUE, True), (0.0, 0.0), ((0.0, 0.0), (tx, ty))),
             "prompter_target": (state(sm.HOLD_TARGET, True), (tx, ty), None),
             "prompter_clench": (state(sm.CLENCH, True), (tx, ty), None),
             "prompter_return": (state(sm.MOVE_BACK, True), (rx, ry), ((rx, ry), (0.0, 0.0)))}
    S.FIG.mkdir(parents=True, exist_ok=True)
    images = []
    for name, (st, cursor, arrow) in shots.items():
        w = W.CenterOutWidget(cfg, targets)
        w.resize(SIDE, SIDE)
        w.setFrame(st, cursor)
        img = w.grab().toImage()
        img.setDevicePixelRatio(1)
        if arrow:
            drawArrow(img, *arrow, start_gap=cfg["cursorSize"] * 1.9, end_gap=cfg["targetSize"] * 1.25
                      if arrow[1] != (0.0, 0.0) else cfg["cursorSize"] * 1.9)
        if not DARK:  # a thin frame so the screen reads as a screen on a white slide
            from PySide6.QtGui import QColor, QPainter, QPen

            fp = QPainter(img)
            fp.setPen(QPen(QColor(190, 190, 196), 6))
            fp.drawRect(3, 3, img.width() - 6, img.height() - 6)
            fp.end()
        img.save(str(S.FIG / f"{name}.png"))
        images.append(img)
        print("wrote", S.FIG / f"{name}.png", img.width(), "x", img.height())

    # side by side, with a small gap
    from PySide6.QtGui import QColor, QImage, QPainter

    gap = 40
    strip = QImage(sum(i.width() for i in images) + gap * (len(images) - 1), images[0].height(), QImage.Format_RGB32)
    strip.fill(QColor("white"))
    p = QPainter(strip)
    x = 0
    for i in images:
        p.drawImage(x, 0, i)
        x += i.width() + gap
    p.end()
    strip.save(str(S.FIG / "prompter_strip.png"))
    print("wrote", S.FIG / "prompter_strip.png")


def drawArrow(img, start, end, start_gap, end_gap) -> None:
    """A light arrow from start to end (workspace units, y up), stopping short of both ends."""
    import math

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

    half = 0.9 * min(img.width(), img.height()) / 2  # widget.AREA_FRACTION
    cx, cy = img.width() / 2, img.height() / 2
    (x0, y0), (x1, y1) = start, end
    d = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    a = (x0 + ux * start_gap, y0 + uy * start_gap)
    b = (x1 - ux * end_gap, y1 - uy * end_gap)
    px = lambda q: QPointF(cx + q[0] * half, cy - q[1] * half)  # noqa: E731
    A, B = px(a), px(b)
    col = QColor(255, 255, 255, 120) if DARK else QColor(0, 0, 0, 90)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    head, wing = 34, 17
    vx, vy = ux, -uy  # screen direction
    base = QPointF(B.x() - vx * head, B.y() - vy * head)
    p.setPen(QPen(col, 7, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(A, base)
    p.setPen(Qt.NoPen)
    p.setBrush(col)
    p.drawPolygon(QPolygonF([B, QPointF(base.x() - vy * wing, base.y() + vx * wing),
                             QPointF(base.x() + vy * wing, base.y() - vx * wing)]))
    p.end()


if __name__ == "__main__":
    main()
