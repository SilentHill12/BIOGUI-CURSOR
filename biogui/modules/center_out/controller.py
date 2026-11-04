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


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from biogui.controllers import MainController
from biogui.views import MainWindow

from .closed_loop import ClosedLoopStateMachine
from .config import loadCenterOutConfig
from .decoder import loadDecoder
from .runner import TaskRunner
from .schedule import TrialSchedule
from .session_log import SessionLogger, fileStamp, sidecarPaths
from .sources import makeSource
from .state_machine import START_TRIGGER, TaskStateMachine
from .widget import CenterOutWidget

_logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parents[3]

# Sidecar files go here when no data source records to a file
FALLBACK_DIR = str(REPO_DIR / "Data")


def decoderFile(config: dict) -> str:
    """The config's decoder path; relative paths are from the repository folder."""
    return str((REPO_DIR / config["decoder"]["path"]).resolve())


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
        self.summaryLabel = QLabel("", self.groupBox)

        boxLayout = QVBoxLayout(self.groupBox)
        boxLayout.addWidget(self.browseButton)
        boxLayout.addWidget(self.pathLabel)
        boxLayout.addWidget(self.summaryLabel)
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
        self.pathLabel.setText(filePath)
        if config["source"] == "decoded":
            self.summaryLabel.setText(f"{config['nTrials']} trials, closed loop")
        else:
            sm = TaskStateMachine(config, TrialSchedule(config["nTrials"], config["nTargets"], 0))
            self.summaryLabel.setText(
                f"{config['nTrials']} trials, {sm.duration_s / 60:.1f} min, source: {config['source']}"
            )
        self._controller.armTriggers()
        return True

    def _checkHandler(self, checked: bool) -> None:
        if checked:
            self._controller.armTriggers()
        else:
            self._controller.stopTask("module disabled")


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

        schedule = TrialSchedule(config["nTrials"], config["nTargets"], config["seed"])
        closedLoop = config["source"] == "decoded"
        stateMachine = (ClosedLoopStateMachine if closedLoop else TaskStateMachine)(config, schedule)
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
        return True

    def _stopDecoding(self) -> None:
        if self._emgController is not None:
            self._emgController.rawSignalsReady.disconnect(self._onRawSignals)
        self._emgController = self._decoder = self._liveFeatures = self._source = None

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
            now = time.perf_counter()
            if self._logger is not None:
                self._logger.logDecoder(now, time.time() * 1000, data["emg"].acq_ts, window.device_ts_us,
                                        velocity, (now - started) * 1000)

    def _onFrame(self) -> None:
        if self._runner is None:
            return
        state, cursor = self._runner.tick()
        if self._liveFeatures is not None and state.kind != "start":
            self._liveFeatures.finishCalibration()
            if self._widget is not None:
                self._widget.setStatus("" if self._liveFeatures.calibrated else "waiting for EMG")
        if self._widget is not None:
            self._widget.setFrame(state, cursor)
        if self._runner.done:
            # Keep the DONE screen up until streaming stops or the window is closed.
            self._frameTimer.stop()
            self._runner.stop("completed")
            self._runner = None
            self._stopDecoding()

    def stopTask(self, reason: str) -> None:
        """Stop the task, close its window and set the trigger back to 0."""
        if self._stopping:
            return
        self._stopping = True
        try:
            self._frameTimer.stop()
            if self._runner is not None:
                self._runner.stop(reason)
                self._runner = None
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

    def _onAppClosed(self) -> None:
        self.stopTask("app closed")

    def _onWidgetClosed(self) -> None:
        self.stopTask("window closed")
