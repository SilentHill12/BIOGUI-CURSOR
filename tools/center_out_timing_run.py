"""
Run the center-out module without BIOGUI or hardware and report frame timing.

Fake streaming controllers record setTrigger calls. The sidecar files are written
under --out. Example (no window, Qt offscreen platform):

    python tools/center_out_timing_run.py --config configs/center_out_8.json --offscreen

Without --offscreen the task window opens (as the config says, or full screen
with --fullscreen; Esc stops it).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=str(REPO / "Data" / "timing_runs"))
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args()

    if args.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PySide6.QtCore import QObject, QTimer, Signal
    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

    from biogui.modules.center_out import CenterOutController
    from biogui.modules.center_out.session_log import frameIntervalStats

    class FakeStreamingController:
        def __init__(self, filePath):
            self.filePath = filePath
            self.calls = []

        def setTrigger(self, value):
            self.calls.append((time.perf_counter(), value))

    class FakeMainController(QObject):
        streamingStarted = Signal()
        streamingStopped = Signal()
        appClosed = Signal()
        streamingControllersChanged = Signal()

        def __init__(self, ctrls):
            super().__init__()
            self.streamingControllers = ctrls

    app = QApplication([])
    win = QWidget()
    win.moduleContainer = QWidget(win)
    QVBoxLayout(win.moduleContainer)

    os.makedirs(args.out, exist_ok=True)
    ctrl = FakeStreamingController(os.path.join(args.out, "timing"))
    main = FakeMainController({"fake": ctrl})
    module = CenterOutController(fullScreen=True if args.fullscreen else None, fallbackDir=args.out)
    module.subscribe(main, win)
    if not module.configWidget.loadConfig(args.config):
        sys.exit(1)
    module.configWidget.groupBox.setChecked(True)

    def poll():
        if not module.running:
            main.streamingStopped.emit()
            app.quit()

    main.streamingStarted.emit()
    pollTimer = QTimer()
    pollTimer.timeout.connect(poll)
    pollTimer.start(200)
    app.exec()

    logger = module.logger
    stats = frameIntervalStats(logger.frameTimes)
    with open(logger.jsonPath) as f:
        session = json.load(f)
    lags = [
        (s["observed_start_perf"] - s["planned_start_perf"]) * 1000
        for s in session["segments"]
        if s["observed_start_perf"] is not None
    ]
    lags.sort()
    print(json.dumps(
        {
            "frameLog": logger.csvPath,
            "status": session["status"],
            "frameIntervals_ms": stats,
            "triggerCalls": len(ctrl.calls),
            "segments": len(session["segments"]),
            "triggerLag_ms": {
                "median": lags[len(lags) // 2],
                "p99": lags[int(0.99 * (len(lags) - 1))],
                "max": lags[-1],
            },
        },
        indent=1,
    ))


if __name__ == "__main__":
    main()
