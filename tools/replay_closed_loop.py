"""
Replay a recorded session through the real closed-loop module, with no headset.

    python tools/replay_closed_loop.py sessions/subject1_newcoords/<stamp> --config configs/center_out_closed_loop.json --trials 4

The recording's packets are sent at their recorded pace to the real CenterOutController
over the same signal BIOGUI uses, so features, decoder, cursor, task logic and logs
all run as they would live. It then checks that the logged decoder outputs equal the
same packets run through the features and decoder directly, and reports how long
decoding took.

This tests the plumbing, not control: the EMG was recorded without this cursor on
screen, so nothing is responding to it. Expect mostly timeouts.

Add --offscreen to run with no window.
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def direct_outputs(pkts, decoderPath: str, firstTs: float, decoderConfig: dict | None = None) -> dict:
    """
    Decoder outputs for the same packets with no Qt, task or cursor involved, calibrating
    just before the packet that gave the first logged output, as the live run did.
    """
    from biogui.modules.center_out.decoder import loadDecoder

    decoder, live, _ = loadDecoder(decoderPath)
    d = decoderConfig or {}
    if "fixedLevel" in d:  # as the live run applies it
        live.setFixedLevel(d["fixedLevel"])
    if hasattr(decoder, "setDynamics"):  # Kalman settings from the config, as the live run applies them
        decoder.setDynamics(d.get("kalmanTau_s"), d.get("kalmanProcessScale"), live.spec["step_s"])
    out = {}
    for emg, ts, _ in pkts:
        if float(ts[-1, 0]) + 2507 >= firstTs:
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                out[round(w.device_ts_us)] = decoder.predict(w.x)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="kept session folder")
    ap.add_argument("--config", required=True)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--out", default=str(REPO / "Data" / "replay"))
    ap.add_argument("--offscreen", action="store_true")
    args = ap.parse_args()
    if args.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from align_session import findSessionFiles
    from check_trigger_alignment import readBio
    from PySide6.QtCore import QObject, QTimer, Signal
    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
    from train_placeholder_decoder import packets

    from biogui.modules.center_out import CenterOutController
    from biogui.modules.center_out.config import loadCenterOutConfig
    from biogui.modules.center_out.controller import decoderFile
    from biogui.utils import SigData

    config, err = loadCenterOutConfig(args.config)
    if config is None:
        sys.exit(err)
    config["nTrials"] = args.trials
    _, _, bioPath = findSessionFiles(args.folder)
    pkts = list(packets(readBio(bioPath)))

    class FakeStreamingController(QObject):
        rawSignalsReady = Signal(list)
        sigInfo = {"emg": {}, "ts": {}}

        def __init__(self, filePath):
            super().__init__()
            self.filePath = filePath
            self.triggers = []

        def setTrigger(self, value):
            self.triggers.append(value)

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
    ctrl = FakeStreamingController(os.path.join(args.out, "replay"))
    main_ = FakeMainController({"fake": ctrl})
    module = CenterOutController(fullScreen=False, fallbackDir=args.out)
    module.subscribe(main_, win)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in config.items()}, f)
        if not module.configWidget.loadConfig(path, quiet=True):
            sys.exit("could not load the config or its decoder")
    module.configWidget.groupBox.setChecked(True)

    state = {"i": 0}

    def sendPacket():
        if state["i"] >= len(pkts):
            return
        emg, ts, _ = pkts[state["i"]]
        state["i"] += 1
        import time

        ctrl.rawSignalsReady.emit([SigData("emg", emg, time.time()), SigData("ts", ts, time.time())])

    def poll():
        if not module.running:
            main_.streamingStopped.emit()
            app.quit()

    main_.streamingStarted.emit()
    packetTimer = QTimer()
    packetTimer.timeout.connect(sendPacket)
    packetTimer.start(100)
    pollTimer = QTimer()
    pollTimer.timeout.connect(poll)
    pollTimer.start(200)
    app.exec()

    logger = module.logger
    with open(logger.jsonPath, encoding="utf-8") as f:
        session = json.load(f)
    with open(logger.decoderPath, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"status {session['status']} ({session['endReason']}); {state['i']} packets sent, {len(rows)} decoder outputs")
    for r in session["trials"]:
        print(f"  trial {r['trial']:2d} target {r['target']}: {r['outcome']}  reach {r['reach_ms']} ms"
              f"  return {r.get('return_ms')} ms")
    print(f"  target hits {sum(r.get('target_hit', False) for r in session['trials'])}, "
          f"returns {sum(r.get('returned', False) for r in session['trials'])}")
    if not rows:
        sys.exit("FAIL: no decoder outputs")

    # A packet gives its outputs all at once, so what matters is the time between packets
    gaps = np.diff([float(r["t_perf"]) for r in rows]) * 1000
    proc = np.array([float(r["process_ms"]) for r in rows])
    print(f"  new decoder outputs every {np.median(gaps[gaps > 10]):.1f} ms (median, between packets); "
          f"processing a packet: median {np.median(proc):.2f} ms, max {proc.max():.2f} ms")

    direct = direct_outputs(pkts, decoderFile(config), float(rows[0]["device_ts_us"]), config["decoder"])
    diffs = []
    for r in rows:
        v = direct.get(round(float(r["device_ts_us"])))
        if v is None:
            sys.exit(f"FAIL: the direct run has no output at headset time {r['device_ts_us']}")
        diffs.append(max(abs(float(r["decoded_vx"]) - v[0]), abs(float(r["decoded_vy"]) - v[1])))
    print(f"  live vs direct decoder outputs: largest difference {max(diffs):.2e} over {len(diffs)} outputs "
          "(the log keeps 6 decimals)")
    print("  OK" if max(diffs) < 2e-6 else "FAIL: live and direct outputs differ")
    print(f"  files: {logger.csvPath}")


if __name__ == "__main__":
    main()
