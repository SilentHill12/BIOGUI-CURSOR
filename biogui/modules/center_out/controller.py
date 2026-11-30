"""
BIOGUI module running the eight-target center-out task (tongue cursor).

Load a config JSON in the module panel and tick the box. When streaming starts,
the task window opens on the subject's screen: a START screen, then the trials.
The trigger is set at the start of every segment on all streaming controllers
(see state_machine.py for the codes). Two sidecar files are written next to the
recording (see session_log.py). The task stops when it is done, when streaming
stops, when the app closes, or when its window is closed (Esc).

With "source": "decoded" in the config the loop is closed: each EMG packet goes
through live_features.py and the decoder (decoder.py), the decoded velocity moves the
cursor (DecodedSource), and the cursor ends the movement phases (closed_loop.py).
With a clench decoder (analysis/clench_detect.py --save-model), its clench probability
also goes through a ClickDetector (click.py): the cursor freezes while a clench is
detected, and each click is logged and flashed on screen.

A "random_pursuit" config (pursuit.py) runs closed loop with a clench decoder: one target
at a time at a random spot, reached, held, then selected with a click.

A "free_cursor" config (pursuit.py) runs the decoder with no targets, for trying and tuning
it. With "systemMouse": {"enabled": true} it also drives the Windows pointer while the free
segment runs, and with "clicks": true its clicks are left clicks (system_mouse.py: Escape
anywhere or a hand on the mouse lets go, M in the task window takes the pointer again).

A config with "finetune" is a calibration: once it has run to the end and streaming
stops (the .bio is written by then), tools/finetune_session.py runs in a separate
process. The panel shows its progress, and when it succeeds the closed-loop config it
updated is loaded in the panel, ready for the next streaming.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from biogui.controllers import MainController
from biogui.views import MainWindow

from .click import DEFAULT_REARM_WINDOWS, ClickDetector
from .closed_loop import ClosedLoopStateMachine
from .config import loadCenterOutConfig
from .decoder import loadDecoder
from .pursuit import FREE_TASK, PURSUIT_TASK, FreeCursorStateMachine, PursuitSchedule, PursuitStateMachine
from .runner import TaskRunner
from .schedule import TrialSchedule
from .session_log import SessionLogger, fileStamp, sidecarPaths
from .sources import makeSource
from .state_machine import START_TRIGGER, TaskStateMachine
from .system_mouse import SMALL_WINDOW_PX, SystemMouse, Win32Mouse
from .widget import CenterOutWidget

_logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parents[3]

# Sidecar files go here when no data source records to a file
FALLBACK_DIR = str(REPO_DIR / "Data")


def decoderFile(config: dict) -> str:
    """The config's decoder path; relative paths are from the repository folder."""
    return str((REPO_DIR / config["decoder"]["path"]).resolve())


def _wrappable(text: str) -> str:
    """Text that a word-wrapped QLabel may break after '_', '/', '\', '-' and '.' too (long file names in a narrow
    panel); zero-width spaces, so it reads the same."""
    for ch in "_/-." + chr(92):
        text = text.replace(ch, ch + "​")
    return text


class _CenterOutConfigWidget(QWidget):
    """Module panel: enable box, config browser, and a one-line summary."""

    def __init__(self, controller: "CenterOutController") -> None:
        super().__init__()
        self._controller = controller
        self._config: dict = {}
        self._configPath = ""

        self.groupBox = QGroupBox("Center-out task", self)
        self.groupBox.setCheckable(True)
        self.groupBox.setChecked(False)
        self.browseButton = QPushButton("Browse config", self.groupBox)
        self.pathLabel = QLabel("No config loaded", self.groupBox)
        self.pathLabel.setWordWrap(True)
        self.pathLabel.setTextFormat(Qt.PlainText)
        self.summaryLabel = QLabel("", self.groupBox)
        self.summaryLabel.setWordWrap(True)
        self.statusLabel = QLabel("", self.groupBox)  # calibration / fine-tuning progress
        self.statusLabel.setWordWrap(True)

        boxLayout = QVBoxLayout(self.groupBox)
        boxLayout.addWidget(self.browseButton)
        boxLayout.addWidget(self.pathLabel)
        boxLayout.addWidget(self.summaryLabel)
        boxLayout.addWidget(self.statusLabel)

        # Live tuning of the running closed loop (also: arrow keys, [ ], Page Up / Down in the task window)
        self.tuningBox = QGroupBox("Live tuning (closed loop)", self.groupBox)
        grid = QGridLayout(self.tuningBox)
        grid.setColumnStretch(1, 1)
        self.tuningLabels: dict[str, QLabel] = {}
        for row, (name, label) in enumerate((("gain", "Gain (↑ ↓)"), ("kalmanTau_s", "Kalman memory τ, s ([ ])"),
                                             ("kalmanProcessScale", "Kalman process scale (PgUp PgDn)"))):
            minus, plus, value = QPushButton("−"), QPushButton("+"), QLabel("—")
            for b in (minus, plus):
                b.setFixedWidth(32)
            minus.clicked.connect(lambda _=False, n=name: controller.tune(n, -1))
            plus.clicked.connect(lambda _=False, n=name: controller.tune(n, 1))
            value.setAlignment(Qt.AlignCenter)
            value.setMinimumWidth(64)
            font = value.font()
            font.setBold(True)
            value.setFont(font)
            name_ = QLabel(label)
            name_.setWordWrap(True)
            grid.addWidget(name_, 2 * row, 0, 1, 3)  # the setting's name on its own line, then  -  value  +
            grid.addWidget(minus, 2 * row + 1, 0)
            grid.addWidget(value, 2 * row + 1, 1)
            grid.addWidget(plus, 2 * row + 1, 2)
            self.tuningLabels[name] = value
        self.tuningBox.setEnabled(False)
        boxLayout.addWidget(self.tuningBox)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.groupBox)

        self.groupBox.clicked.connect(self._checkHandler)
        self.browseButton.clicked.connect(self._browseConfig)

    @property
    def config(self) -> dict:
        return self._config

    @property
    def enabled(self) -> bool:
        return self.groupBox.isChecked() and bool(self._config)

    def _browseConfig(self) -> None:
        filePath, _ = QFileDialog.getOpenFileName(
            self, "Load center-out config", filter="*.json"
        )
        if filePath:
            self.loadConfig(filePath)

    @property
    def configPath(self) -> str:
        return self._configPath

    def setStatus(self, text: str) -> None:
        self.statusLabel.setText(text)

    def showTuning(self, values: dict | None) -> None:
        """Current live-tuning values ({setting: value or None}), or None when no closed loop runs."""
        self.tuningBox.setEnabled(values is not None)
        for name, label in self.tuningLabels.items():
            v = (values or {}).get(name)
            label.setText("—" if v is None else f"{v:.3g}")

    def setEnabledChecked(self, checked: bool) -> None:
        """Tick or untick the box from code, with the same effect as clicking it."""
        self.groupBox.setChecked(checked)
        self._checkHandler(checked)

    def loadConfig(self, filePath: str, quiet: bool = False) -> bool:
        config, err = loadCenterOutConfig(filePath)
        if config is None:
            if quiet:
                _logger.warning("Invalid center-out config %s: %s", filePath, err)
            else:
                QMessageBox.critical(self, "Invalid center-out config", err)
            return False
        if config["source"] == "decoded":
            try:
                loadDecoder(decoderFile(config))
            except ValueError as e:
                if quiet:
                    _logger.warning("Invalid decoder in %s: %s", filePath, e)
                else:
                    QMessageBox.critical(self, "Invalid decoder", str(e))
                return False
        self._config = config
        self._configPath = filePath
        self.pathLabel.setText(_wrappable(Path(filePath).name))
        self.pathLabel.setToolTip(filePath)
        if config["task"] == FREE_TASK:
            self.summaryLabel.setText(f"free cursor for {config['duration_s']:g} s (closed loop, no targets), decoder "
                                      f"{_wrappable(Path(config['decoder']['path']).name)}")
        elif config["task"] == PURSUIT_TASK:
            self.summaryLabel.setText(f"{config['nTrials']} targets, random pursuit (closed loop), decoder "
                                      f"{_wrappable(Path(config['decoder']['path']).name)}")
        elif config["source"] == "decoded":
            self.summaryLabel.setText(f"{config['nTrials']} trials, closed loop, decoder "
                                      f"{_wrappable(Path(config['decoder']['path']).name)}")
        else:
            sm = TaskStateMachine(config, TrialSchedule(config["nTrials"], config["nTargets"], 0, config["idleTrials"]))
            self.summaryLabel.setText(
                f"{config['nTrials']} trials, {sm.duration_s / 60:.1f} min, source: {config['source']}"
                + (", then fine-tunes" if config["finetune"] else "")
            )
        self._controller.armTriggers()
        return True

    def _checkHandler(self, checked: bool) -> None:
        if checked:
            self._controller.armTriggers()
        else:
            self._controller.stopTask("module disabled")


# Live tuning: (factor per step, lowest, highest)
TUNING_STEPS = {"gain": (1.1, 0.1, 10.0), "kalmanTau_s": (1.25, 0.01, 5.0), "kalmanProcessScale": (1.5, 0.01, 100.0)}


class CenterOutController(QObject):
    """
    Controller of the center-out task module.

    Parameters
    ----------
    fullScreen : bool or None
        Override the config's "fullScreen" (None: use the config).
    fallbackDir : str
        Where sidecar files go when no data source records to a file.
    """

    def __init__(self, fullScreen: bool | None = None, fallbackDir: str = FALLBACK_DIR) -> None:
        super().__init__()
        self._fullScreen = fullScreen
        self._fallbackDir = fallbackDir
        self._confWidget = _CenterOutConfigWidget(self)
        self._streamingControllers: dict = {}
        self._mainWin: MainWindow | None = None

        self._frameTimer = QTimer(self)
        self._frameTimer.setTimerType(Qt.PreciseTimer)
        self._frameTimer.timeout.connect(self._onFrame)

        self._runner: TaskRunner | None = None
        self._logger: SessionLogger | None = None
        self._widget: CenterOutWidget | None = None
        self._stopping = False

        # Closed loop
        self._decoder = None
        self._liveFeatures = None
        self._source = None
        self._emgController = None
        self._clicker: ClickDetector | None = None  # clench decoders only
        self._stateMachine = None  # the running task's state machine
        self._mouse: SystemMouse | None = None  # free cursor with "systemMouse" enabled
        self._dockWin = self._ringWin = self._scanner = None  # its dock, snap ring and UI Automation scanner
        self._mouseReleasedAt = float("-inf")  # perf time of the last disengage (Esc debounce)

        # Calibration, then fine-tuning
        self._pendingFinetune: tuple[str, dict] | None = None  # (session JSON, finetune settings)
        self._finetuneProc: QProcess | None = None
        self._finetuneLines: list[str] = []
        self._finetuneSettings: dict | None = None

    @property
    def configWidget(self) -> _CenterOutConfigWidget:
        return self._confWidget

    @property
    def logger(self) -> SessionLogger | None:
        """Logger of the current or last session."""
        return self._logger

    @property
    def running(self) -> bool:
        return self._runner is not None

    # ---------- BIOGUI module interface ----------

    def subscribe(self, mainController: MainController, mainWin: MainWindow) -> None:
        mainWin.moduleContainer.layout().addWidget(self._confWidget)
        mainController.streamingStarted.connect(self.startTask)
        mainController.streamingStopped.connect(self._onStreamingStopped)
        mainController.appClosed.connect(self._onAppClosed)
        mainController.streamingControllersChanged.connect(self.armTriggers)
        self._streamingControllers = mainController.streamingControllers
        self._mainWin = mainWin

    def unsubscribe(self, mainController: MainController, mainWin: MainWindow) -> None:
        self.stopTask("module removed")
        mainWin.moduleContainer.layout().removeWidget(self._confWidget)
        self._confWidget.deleteLater()
        mainController.streamingStarted.disconnect(self.startTask)
        mainController.streamingStopped.disconnect(self._onStreamingStopped)
        mainController.appClosed.disconnect(self._onAppClosed)
        mainController.streamingControllersChanged.disconnect(self.armTriggers)

    # ---------- Triggers ----------

    def _setTrigger(self, value: int) -> None:
        for ctrl in self._streamingControllers.values():
            ctrl.setTrigger(value)

    def armTriggers(self) -> None:
        """
        Set the trigger to 0 before streaming starts.

        BIOGUI only adds a trigger channel to a recording if the trigger is set
        when the file opens, and the file opens slightly before streamingStarted
        reaches modules. Setting it here makes the first recording safe too.
        """
        if self._confWidget.enabled and self._runner is None:
            self._setTrigger(START_TRIGGER)

    # ---------- Task flow ----------

    def _recordingPaths(self) -> dict[str, str]:
        paths = {}
        for name, ctrl in self._streamingControllers.items():
            filePath = getattr(ctrl, "filePath", None)
            if filePath:
                paths[str(name)] = filePath
        return paths

    def _chooseScreen(self):
        screens = QGuiApplication.screens()
        index = self._confWidget.config.get("screen")
        if index is not None and index < len(screens):
            return screens[index]
        mainScreen = self._mainWin.screen() if self._mainWin is not None else None
        others = [s for s in screens if s is not mainScreen]
        return others[0] if others else QGuiApplication.primaryScreen()

    def _showWidget(self, config: dict) -> None:
        """Full screen, or a floating square window centred on the chosen screen."""
        fullScreen = config["fullScreen"] if self._fullScreen is None else self._fullScreen
        screen = self._chooseScreen()
        if screen is not None:
            self._widget.setScreen(screen)
        mouse = config.get("systemMouse") or {}
        if mouse.get("enabled") and mouse.get("taskWindow") == "small":
            # system mouse: a small window in the bottom-right corner, so the desktop stays visible
            self._widget.setWindowFlag(Qt.WindowStaysOnTopHint, True)
            self._widget.resize(SMALL_WINDOW_PX, SMALL_WINDOW_PX)
            if screen is not None:
                avail = screen.availableGeometry()
                self._widget.move(avail.right() - SMALL_WINDOW_PX - 20, avail.bottom() - SMALL_WINDOW_PX - 40)
            self._widget.show()
            return
        if fullScreen:
            if screen is not None:
                self._widget.move(screen.geometry().topLeft())
            self._widget.showFullScreen()
            return

        if config["stayOnTop"]:
            self._widget.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        side = config["windowSize"]
        if screen is not None:
            avail = screen.availableGeometry()
            side = min(side, avail.width() - 40, avail.height() - 80)
            self._widget.resize(side, side)
            self._widget.move(avail.center().x() - side // 2, avail.center().y() - side // 2)
        else:
            self._widget.resize(side, side)
        self._widget.show()

    def startTask(self) -> None:
        """Start the task (on streamingStarted)."""
        if not self._confWidget.enabled or self._runner is not None:
            return
        config = self._confWidget.config
        if self.finetuning:
            self._confWidget.setStatus("Fine-tuning is still running: task not started. Stop streaming and wait.")
            _logger.warning("Fine-tuning still running; center-out task not started.")
            return
        self._pendingFinetune = None

        closedLoop = config["source"] == "decoded"
        if config["task"] == FREE_TASK:
            schedule = PursuitSchedule(1, 0)
            stateMachine = FreeCursorStateMachine(config, schedule)
        elif config["task"] == PURSUIT_TASK:
            schedule = PursuitSchedule(config["nTrials"], config["seed"])
            stateMachine = PursuitStateMachine(config, schedule)
        else:
            schedule = TrialSchedule(config["nTrials"], config["nTargets"], config["seed"], config["idleTrials"])
            stateMachine = (ClosedLoopStateMachine if closedLoop else TaskStateMachine)(config, schedule)
        self._stateMachine = stateMachine
        source = makeSource(config, stateMachine)
        extra = {}
        if closedLoop and not self._startDecoding(config, source, extra):
            return

        recordings = self._recordingPaths()
        recordingBase = next(iter(recordings.values()), None)
        if recordingBase is None:
            _logger.warning("No data source records to a file; cursor logs go to %s.", self._fallbackDir)
        csvPath, jsonPath = sidecarPaths(recordingBase, self._fallbackDir, fileStamp())
        self._logger = SessionLogger(
            csvPath, jsonPath, config, schedule, stateMachine, extra={"recordings": recordings, **extra}
        )
        self._runner = TaskRunner(stateMachine, source, self._setTrigger, self._logger)

        self._widget = CenterOutWidget(config, stateMachine.targetPositions)
        self._widget.widgetClosed.connect(self._onWidgetClosed)
        self._widget.tuneRequested.connect(self.tune)
        self._startMouse(config)
        self._confWidget.showTuning(self.tuningValues())
        self._showWidget(config)

        self._runner.start()
        self._frameTimer.start(max(1, int(1000 / config["frameRate_hz"])))
        self._onFrame()
        _logger.info("Center-out task started: seed %d, logging to %s", schedule.seed, csvPath)

    # ---------- Closed loop ----------

    def _startDecoding(self, config: dict, source, extra: dict) -> bool:
        """Load the decoder and listen to the raw EMG. False if that is not possible."""
        try:
            self._decoder, self._liveFeatures, bundle = loadDecoder(decoderFile(config))
            if "fixedLevel" in config["decoder"]:  # level held at the calibration's, not the running average
                self._liveFeatures.setFixedLevel(config["decoder"]["fixedLevel"])
        except ValueError as e:
            QMessageBox.critical(self._confWidget, "Invalid decoder", str(e))
            return False
        self._emgController = next(
            (c for c in self._streamingControllers.values() if "emg" in c.sigInfo and "ts" in c.sigInfo), None
        )
        if self._emgController is None:
            QMessageBox.critical(self._confWidget, "No EMG source",
                                 "Closed loop needs a data source with 'emg' and 'ts' signals.")
            return False
        self._source = source
        self._emgController.rawSignalsReady.connect(self._onRawSignals)
        extra["decoder"] = {"file": decoderFile(config), "kind": bundle["kind"], "channels": bundle["channels"],
                            "features": self._liveFeatures.spec, "trained_on": bundle.get("trained_on")}
        if hasattr(self._decoder, "setDynamics"):
            d = config["decoder"]
            self._decoder.setDynamics(d.get("kalmanTau_s"), d.get("kalmanProcessScale"), self._liveFeatures.spec["step_s"])
            extra["decoder"]["dynamics"] = dict(self._decoder.dynamics)
        elif {"kalmanTau_s", "kalmanProcessScale"} & set(config["decoder"]):
            QMessageBox.critical(self._confWidget, "Invalid decoder settings",
                                 "kalmanTau_s / kalmanProcessScale are for Kalman filter decoders only.")
            return False
        self._clicker = None
        if self._decoder.clickSettings is not None:
            # Clench decoder: the click settings saved with the model, unless the config overrides them
            s, d = self._decoder.clickSettings, config["decoder"]
            threshold = d.get("clickThreshold", s["threshold"])
            hold_ms = d.get("clickHold_ms", s["hold_ms"])
            holdWindows = int(round(hold_ms / 1000 / self._liveFeatures.spec["step_s"]))
            self._clicker = ClickDetector(threshold, holdWindows, s.get("rearm_windows", DEFAULT_REARM_WINDOWS))
            extra["click"] = {"threshold": threshold, "hold_ms": hold_ms, "hold_windows": holdWindows,
                              "rearm_windows": self._clicker.rearmWindows}
        elif config["task"] == PURSUIT_TASK:
            QMessageBox.critical(self._confWidget, "Not a clench decoder",
                                 "Random pursuit selects each target with a click: it needs a clench decoder "
                                 "(analysis/clench_detect.py --save-model).")
            self._stopDecoding()
            return False
        return True

    # ---------- System mouse (free cursor) ----------

    def _startMouse(self, config: dict) -> None:
        """With "systemMouse" enabled: the decoder will drive the Windows pointer during the free segment."""
        settings = config.get("systemMouse") or {}
        if not settings.get("enabled"):
            return
        try:
            backend = Win32Mouse()
        except OSError as e:
            QMessageBox.warning(self._confWidget, "System mouse unavailable", f"{e} The task runs without it.")
            return
        targets = None
        if settings["snapRadius_px"] > 0 or settings["sticky"] < 1:
            from .uia_targets import TargetScanner
            self._scanner = TargetScanner(os.getpid(), settings["targetRefresh_s"])
            self._scanner.start()
            scanner = self._scanner
            targets = lambda: scanner.targets  # noqa: E731
        self._mouse = SystemMouse(settings, backend, onEvent=self._onMouseEvent, targets=targets)
        from .dock import DockWindow, RingWindow
        if settings["dock"] != "off":
            self._dockWin = DockWindow()
            self._dockWin.modeClicked.connect(lambda name: self._mouse and self._mouse.selectMode(name))
        if settings["snapRadius_px"] > 0:
            self._ringWin = RingWindow()
        self._widget.escapeCloses = False
        self._widget.escapePressed.connect(self._onEscape)
        self._widget.mouseToggleRequested.connect(self.toggleMouse)
        self._widget.setMouseStatus("mouse: waiting for the cursor")
        _logger.info("System mouse armed: %s", settings)

    def _onMouseEvent(self, event: str, fields: dict) -> None:
        now = time.perf_counter()
        if event == "disengage":
            self._mouseReleasedAt = now
        if self._logger is not None:
            self._logger.logSystemMouse(now, time.time() * 1000, event, fields)
        _logger.info("System mouse %s: %s", event, fields)

    def _releaseMouse(self, reason: str) -> None:
        if self._mouse is not None:
            self._mouse.disengage(reason)
            self._mouse = None
        for w in (self._dockWin, self._ringWin):
            if w is not None:
                w.close()
        if self._scanner is not None:
            self._scanner.stop()
        self._dockWin = self._ringWin = self._scanner = None

    def _updateAssistWindows(self) -> None:
        """The dock and the snap ring follow the mouse state (hidden while the mouse is off)."""
        m = self._mouse
        on = m is not None and m.engaged
        if self._dockWin is not None:
            if on:
                self._dockWin.setButtons(m.dockRects(), m.modes.mode, m.modes.holding)
            elif self._dockWin.isVisible():
                self._dockWin.hide()
        if self._ringWin is not None:
            t = m.captured if on else None
            self._ringWin.showAround(None if t is None else (t.left, t.top, t.right, t.bottom))

    def toggleMouse(self) -> None:
        """M in the task window: let go of the pointer, or take it again (free segment only)."""
        if self._mouse is not None:
            self._mouse.toggle()

    def _onEscape(self) -> None:
        """Esc in the task window, system-mouse mode: let go of the pointer; once let go, close the task."""
        if self._mouse is not None and (self._mouse.engaged or time.perf_counter() - self._mouseReleasedAt < 1.0):
            self._mouse.disengage("Escape", byUser=True)  # (the global Esc poll may have done it already)
        elif self._widget is not None:
            self._widget.close()

    def _mouseStatusText(self) -> str:
        m = self._mouse
        if m.engaged and m.blocked:
            fix = "" if m.admin else ": run BIOGUI as administrator"
            return f"MOUSE BLOCKED by a protected window (e.g. On-Screen Keyboard){fix}  (Esc: off)"
        if m.engaged:
            mode = m.modes.mode + (" (holding)" if m.modes.holding else "")
            return "MOUSE ON" + (f" + clicks: {mode}" if m.clicksEnabled else "") + "  (Esc: off)"
        return "mouse off  (M: on)"

    def _stopDecoding(self) -> None:
        self._releaseMouse("decoding stopped")
        if self._emgController is not None:
            self._emgController.rawSignalsReady.disconnect(self._onRawSignals)
        self._emgController = self._decoder = self._liveFeatures = self._source = None
        self._clicker = None
        self._confWidget.showTuning(None)

    def tuningValues(self) -> dict | None:
        """The live-tunable settings of the running closed loop, or None."""
        if self._source is None or not hasattr(self._source, "setGain"):
            return None
        dyn = getattr(self._decoder, "dynamics", None) or {}
        return {"gain": self._source.gain, "kalmanTau_s": dyn.get("tau_s"),
                "kalmanProcessScale": dyn.get("processScale")}

    def tune(self, name: str, direction: int) -> None:
        """One step up (+1) or down (-1) of a live setting; logged in the session file."""
        values = self.tuningValues()
        if values is None or values.get(name) is None:
            return
        factor, lo, hi = TUNING_STEPS[name]
        value = min(max(values[name] * factor ** direction, lo), hi)
        if name == "gain":
            self._source.setGain(value)
        elif name == "kalmanTau_s":
            self._decoder.setDynamics(tau_s=value, dt=self._liveFeatures.spec["step_s"])
        else:
            self._decoder.setDynamics(processScale=value, dt=self._liveFeatures.spec["step_s"])
        if self._logger is not None:
            self._logger.logTuning(time.perf_counter(), time.time() * 1000, name, value)
        self._confWidget.showTuning(self.tuningValues())
        _logger.info("Live tuning: %s = %.4g", name, value)

    def _onRawSignals(self, signals: list) -> None:
        """Each packet: features, then decoded velocity for the cursor."""
        if self._liveFeatures is None or self._runner is None:
            return
        data = {s.sigName: s for s in signals}
        started = time.perf_counter()
        for window in self._liveFeatures.process(data["emg"].data, data["ts"].data):
            if window.x is None:
                continue
            velocity = self._decoder.predict(window.x)
            self._source.setVelocity(*velocity)
            clench = engaged = click = None
            if self._clicker is not None:
                clench = self._decoder.clench
                # no clicks until the CNN has a full receptive field of history (~1.5 s after START)
                click = self._clicker.update(clench) if getattr(self._decoder, "warm", True) else False
                engaged = self._clicker.engaged
                self._source.setFrozen(engaged)  # the cursor holds still while a clench is detected
            now = time.perf_counter()
            wall_ms = time.time() * 1000
            if self._logger is not None:
                self._logger.logDecoder(now, wall_ms, data["emg"].acq_ts, window.device_ts_us,
                                        velocity, (now - started) * 1000, clench, engaged, click)
                if click:
                    self._logger.logClick(now, wall_ms, window.device_ts_us, clench)
            if click and self._mouse is not None:
                self._mouse.click()  # logged by _onMouseEvent (blocked over BIOGUI's own windows)
            if click and hasattr(self._stateMachine, "click"):
                self._stateMachine.click()  # random pursuit: a click selects the held target
            if self._widget is not None and self._clicker is not None:
                self._widget.setClench(engaged, self._clicker.clicks, click)

    def _onFrame(self) -> None:
        if self._runner is None:
            return
        state, cursor = self._runner.tick()
        if self._liveFeatures is not None and state.kind != "start":
            self._liveFeatures.finishCalibration()
            if self._widget is not None:
                self._widget.setStatus("" if self._liveFeatures.calibrated else "waiting for EMG")
        if self._mouse is not None:
            self._mouse.pollEscape()
            self._mouse.setLive(state.kind == "trial" and state.cursorLive and self._liveFeatures is not None
                                and self._liveFeatures.calibrated)
            self._mouse.move(*self._source.velocity, time.perf_counter(), frozen=self._source.frozen)
            self._updateAssistWindows()
            if self._widget is not None:
                self._widget.setMouseStatus(self._mouseStatusText())
        if self._widget is not None:
            self._widget.setFrame(state, cursor)
        if self._runner.done:
            self._releaseMouse("task done")
            if self._widget is not None:
                self._widget.escapeCloses = True
                self._widget.setMouseStatus("")
            # Keep the DONE screen up until streaming stops or the window is closed.
            self._frameTimer.stop()
            self._runner.stop("completed")
            self._runner = None
            self._stateMachine = None
            self._stopDecoding()
            finetune = self._confWidget.config.get("finetune")
            if finetune and self._logger is not None:
                self._pendingFinetune = (self._logger.jsonPath, dict(finetune))
                self._confWidget.setStatus("Calibration done. Stop streaming to start fine-tuning.")
                if self._widget is not None:
                    self._widget.setStatus("calibration done: stop streaming to fine-tune")

    def stopTask(self, reason: str) -> None:
        """Stop the task, close its window and set the trigger back to 0."""
        if self._stopping:
            return
        self._stopping = True
        try:
            self._frameTimer.stop()
            self._releaseMouse(reason)  # first, so the release is in the session file
            if self._runner is not None:
                self._runner.stop(reason)
                self._runner = None
                self._stateMachine = None
                self._stopDecoding()
            if self._widget is not None:
                widget, self._widget = self._widget, None
                widget.close()
                widget.deleteLater()
            # After stopStreaming BIOGUI resets the trigger to None; 0 keeps the
            # next recording's trigger channel.
            if self._confWidget.groupBox.isChecked():
                self._setTrigger(START_TRIGGER)
        finally:
            self._stopping = False

    def _onStreamingStopped(self) -> None:
        self.stopTask("streaming stopped")
        if self._pendingFinetune is not None:
            jsonPath, settings = self._pendingFinetune
            self._pendingFinetune = None
            self.startFinetune(jsonPath, settings)

    def _onAppClosed(self) -> None:
        self.stopTask("app closed")
        if self.finetuning:
            self._finetuneProc.kill()
            self._finetuneProc.waitForFinished(3000)

    def _onWidgetClosed(self) -> None:
        self.stopTask("window closed")


    # ---------- Fine-tuning after a calibration ----------

    @property
    def finetuning(self) -> bool:
        return self._finetuneProc is not None and self._finetuneProc.state() != QProcess.NotRunning

    def finetuneCommand(self, jsonPath: str, settings: dict) -> list[str]:
        """Arguments for tools/finetune_session.py (run with this Python, from the repository folder)."""
        cmd = [str(REPO_DIR / "tools" / "finetune_session.py"), jsonPath, "--subject", settings["subject"],
               "--from", settings["from"], "--config", settings["closedLoopConfig"]]
        for d in settings.get("decoders", []):  # more decoders recalibrated on the same calibration
            cmd += ["--also", d["kind"], d.get("from", "-"), d["closedLoopConfig"]]
        return cmd

    def startFinetune(self, jsonPath: str, settings: dict) -> None:
        """Run the fine-tuning of a finished calibration in a separate process."""
        if self.finetuning:
            return
        proc = QProcess(self)
        proc.setWorkingDirectory(str(REPO_DIR))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")  # progress lines as they come
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._onFinetuneOutput)
        proc.finished.connect(self._onFinetuneFinished)
        proc.errorOccurred.connect(self._onFinetuneError)
        self._finetuneProc, self._finetuneLines, self._finetuneSettings = proc, [], settings
        self._confWidget.setStatus(f"Fine-tuning {Path(settings['from']).name} on the calibration... "
                                   "Wait before starting the closed loop.")
        _logger.info("Fine-tuning: %s", " ".join(self.finetuneCommand(jsonPath, settings)))
        proc.start(sys.executable, self.finetuneCommand(jsonPath, settings))

    def _onFinetuneOutput(self) -> None:
        if self._finetuneProc is None:
            return
        text = bytes(self._finetuneProc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in text.splitlines():
            if line.strip() and "Warning" not in line:
                self._finetuneLines.append(line.rstrip())
                _logger.info("finetune: %s", line.rstrip())
                self._confWidget.setStatus("Fine-tuning... " + line.strip()[:120])

    def _onFinetuneError(self, error) -> None:
        if error == QProcess.FailedToStart:
            self._confWidget.setStatus(f"Fine-tuning could not start ({sys.executable}).")
            self._finetuneProc = None

    def _onFinetuneFinished(self, exitCode: int, exitStatus) -> None:
        self._onFinetuneOutput()
        settings, lines = self._finetuneSettings, self._finetuneLines
        self._finetuneProc = None
        if exitCode != 0 or exitStatus != QProcess.NormalExit:
            tail = "\n".join(lines[-8:]) or "(no output)"
            self._confWidget.setStatus(f"Fine-tuning failed (exit {exitCode}); the closed-loop config is unchanged.")
            QMessageBox.warning(self._confWidget, "Fine-tuning failed", tail)
            return
        check = [ln.strip() for ln in lines if ln.strip().startswith(("as is", "re-standardized", "fine-tuned"))]
        saved = next((ln for ln in lines if ln.startswith("saved ")), "")
        path = settings["closedLoopConfig"]
        loaded = self._confWidget.loadConfig(path if os.path.isabs(path) else str(REPO_DIR / path))
        status = ["Fine-tuned. " + saved[len("saved "):]]
        if check:
            status.append("Check (±45°, ±22.5°, reach trials): " + "; ".join(" ".join(c.split()) for c in check))
        clicks = [ln.strip()[len("clicks "):] for ln in lines if ln.strip().startswith("clicks ") and "/min" in ln]
        if clicks:  # clench models only
            status.append("Clicks (clenches clicked, false/min): " + "; ".join(" ".join(c.split()) for c in clicks))
        also = [ln[len("also saved "):] for ln in lines if ln.startswith("also saved ")]
        if also:
            status.append("Also recalibrated: " + "; ".join(also))
        status.append(f"Loaded {Path(path).name}: ready for the closed loop." if loaded
                      else f"Could not load {path}.")
        self._confWidget.setStatus("\n".join(status))
