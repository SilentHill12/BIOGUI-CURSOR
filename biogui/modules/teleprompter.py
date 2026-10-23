"""
This module provides a teleprompter that loads sentences from a JSON file,
displays a "START" screen, then displays sentences one by one, uses setTrigger to mark each sentence,
and highlights each word with duration proportional to its length.

JSON structure (supports per-sentence duration & msPerWord):

{
    "sentences": [
        "Simple sentence using automatic duration.",
        {
            "text": "Sentence with explicit duration override.",
            "duration": 3500
        }
    ],
    "durationStart": 1000,
    "durationPerSentence": 2000,
    "numberofRepeatsVoiced": 1,
    "numberofRepeatsSilent": 1,
    "durationRest": 500,
    "msPerWord": 375,
    "labels": ["(1/2)", "(2/2)"]
}

"labels" is optional. When present it must be a list of strings the same length
as "sentences"; labels[i] is shown as a small progress caption while
sentences[i] is on screen. It is never part of the spoken text and never counts
toward any duration. When absent, "(i/n)" captions are generated automatically.

Duration precedence:
1) If a sentence object has "duration", that value is used.
2) Else, if msPerWord is provided and > 0, duration = word_count(sentence) * msPerWord.
3) Else, fall back to global "durationPerSentence".

Internally, config is normalized so that:
- config["sentences"] is a list[str] (all texts)
- config["durations"] is a list[int] (per-sentence durations in ms)

Copyright 2024

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

import json
import logging
import math

from PySide6.QtCore import QObject, Qt, QTimer, Signal, QDateTime
from PySide6.QtGui import QCloseEvent, QColor, QFont
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QWidget, QVBoxLayout

from biogui.controllers import MainController
from biogui.ui.teleprompter_config_widget_ui import Ui_TeleprompterConfigWidget
from biogui.utils import detectTheme
from biogui.views import MainWindow


_logger = logging.getLogger(__name__)


def _loadTeleprompterConfig(filePath: str) -> tuple[dict | None, str]:
    """
    Load and validate a JSON file representing the teleprompter configuration.

    Expected JSON structure (keys):
    Required:
        "sentences",
        "durationStart",
        "durationPerSentence",
        "numberofRepeatsVoiced",
        "numberofRepeatsSilent",
        "durationRest"
    Optional:
        "msPerWord",
        "labels"

    "sentences" elements can be:
        - string: sentence text
        - object: { "text": str, "duration": int (optional) }

    Duration precedence:
        1) Per-sentence 'duration' if present
        2) msPerWord * word_count(sentence) if msPerWord > 0
        3) durationPerSentence global fallback

    Normalization performed:
        - config["sentences"] -> list[str]
        - config["durations"] -> list[int] (same length as sentences)

    Returns:
        (config dict or None, error message)
    """
    with open(filePath, encoding="utf-8") as f:
        config = json.load(f)

    provided = set(config.keys())
    required = {
        "sentences",
        "durationStart",
        "durationPerSentence",
        "numberofRepeatsVoiced",
        "numberofRepeatsSilent",
        "durationRest",
    }
    optional = {"msPerWord", "labels"}

    missing = required - provided
    extra = provided - (required | optional)
    if missing:
        return (
            None,
            "JSON is missing required keys: "
            + ", ".join(sorted(missing)),
        )
    if extra:
        return (
            None,
            "JSON contains unknown keys: "
            + ", ".join(sorted(extra)),
        )

    # Basic scalar validation
    if not isinstance(config["durationStart"], int) or config["durationStart"] < 0:
        return None, "'durationStart' must be a non-negative integer (milliseconds)."
    if not isinstance(config["durationPerSentence"], int) or config["durationPerSentence"] <= 0:
        return None, "'durationPerSentence' must be a positive integer (milliseconds)."
    if not isinstance(config["numberofRepeatsVoiced"], int) or config["numberofRepeatsVoiced"] < 0:
        return None, "'numberofRepeatsVoiced' must be a non-negative integer."
    if not isinstance(config["numberofRepeatsSilent"], int) or config["numberofRepeatsSilent"] < 0:
        return None, "'numberofRepeatsSilent' must be a non-negative integer."
    if not isinstance(config["durationRest"], int) or config["durationRest"] < 0:
        return None, "'durationRest' must be a non-negative integer (milliseconds)."

    ms_per_word = config.get("msPerWord", None)
    if ms_per_word is not None:
        if not isinstance(ms_per_word, int) or ms_per_word <= 0:
            return None, "'msPerWord' must be a positive integer (milliseconds per word) if provided."

    # Labels: optional progress captions, parallel to "sentences"
    raw_labels = config.get("labels", None)
    if raw_labels is not None:
        if not isinstance(raw_labels, list):
            return None, "'labels' must be a list of strings if provided."
        if not all(isinstance(x, str) for x in raw_labels):
            return None, "'labels' must contain only strings."
        if len(raw_labels) != len(config["sentences"]):
            return None, (
                f"'labels' has {len(raw_labels)} entries but 'sentences' has "
                f"{len(config['sentences'])}; they must be the same length."
            )

    # Sentences: allow strings or { "text": str, "duration"?: int }
    raw_sentences = config["sentences"]
    if not isinstance(raw_sentences, list) or len(raw_sentences) == 0:
        return None, "'sentences' must be a non-empty list."

    default_duration = config["durationPerSentence"]

    normalized_sentences: list[str] = []
    normalized_durations: list[int] = []

    for idx, item in enumerate(raw_sentences):
        # Case 1: string
        if isinstance(item, str):
            text = item.strip()
            if text == "":
                return None, f"Sentence at index {idx} is an empty string."

            # Duration precedence: explicit duration (not possible here) -> msPerWord -> default
            if ms_per_word is not None:
                word_count = len(text.split())
                # Ensure at least one word worth of time
                duration = max(word_count, 1) * ms_per_word + 500
            else:
                duration = default_duration

            normalized_sentences.append(text)
            normalized_durations.append(duration)
            continue

        # Case 2: object with 'text' and optional 'duration'
        if isinstance(item, dict):
            text = item.get("text", "")
            if not isinstance(text, str) or text.strip() == "":
                return None, f"Sentence at index {idx} is an object but missing a valid 'text' field."
            text = text.strip()

            if "duration" in item:
                duration = item["duration"]
                if not isinstance(duration, int) or duration <= 0:
                    return None, (
                        f"'duration' for sentence at index {idx} must be a positive integer (milliseconds)."
                    )
            else:
                if ms_per_word is not None:
                    word_count = len(text.split())
                    duration = max(word_count, 1) * ms_per_word
                else:
                    duration = default_duration

            normalized_sentences.append(text)
            normalized_durations.append(duration)
            continue

        # Unsupported type
        return None, (
            f"Sentence at index {idx} must be either a string or an object with "
            f"'text' and optional 'duration'. Got {type(item).__name__}."
        )

    if not normalized_sentences:
        return None, "No valid sentences found in 'sentences' list."

    config["sentences"] = normalized_sentences
    config["durations"] = normalized_durations

    # Normalize labels: use the provided list, else auto-generate "(i/n)".
    n_sentences = len(normalized_sentences)
    if raw_labels is not None:
        config["labels"] = [x.strip() for x in raw_labels]
    else:
        config["labels"] = [f"({i}/{n_sentences})" for i in range(1, n_sentences + 1)]

    _logger.debug(
        "Loaded %d sentences. msPerWord=%s, durationPerSentence=%d, labels=%s",
        len(normalized_sentences),
        ms_per_word,
        default_duration,
        "from file" if raw_labels is not None else "auto-generated",
    )

    return config, ""


class _TeleprompterWidget(QWidget):
    restFinished = Signal()

    def displayRest(self, duration_ms: int) -> None:
        """Display a rest period message."""
        self._modeLabel.setText("<span style='font-size:20px;'>REST</span>")
        self._label.setText(
            "<span style='font-size: 32px; font-weight: bold;'>REST</span>"
        )
        try:
            self._wordTimer.stop()
        except AttributeError:
            pass

        # Start countdown for rest as well
        self._startCountdown(duration_ms)

        self._wordTimer = QTimer(self)
        self._wordTimer.setInterval(duration_ms)
        self._wordTimer.setSingleShot(True)
        self._wordTimer.timeout.connect(self.restFinished.emit)
        self._wordTimer.start()

    """
    Widget that displays text, highlighting each word.

    Attributes
    ----------
    _label: QLabel
        Shows the current text with HTML formatting to highlight words.
    _qColor: QColor
        Text color depending on theme.
    """

    widgetClosed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Teleprompter")
        self.resize(800, 260)

        # Progress caption, e.g. "(12/68)". Deliberately small and dim so it
        # reads as chrome and is not mistaken for text to be spoken.
        self._progressLabel = QLabel(self)
        self._progressLabel.setAlignment(Qt.AlignCenter)
        self._progressLabel.setFont(QFont("Arial", 12))
        self._progressLabel.setText("")

        self._modeLabel = QLabel(self)
        self._modeLabel.setAlignment(Qt.AlignCenter)
        self._modeLabel.setFont(QFont("Arial", 16, QFont.Bold))

        self._label = UILabel = QLabel(self)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setWordWrap(True)
        self._label.setFont(QFont("Arial", 24))
        self._label.setTextFormat(Qt.RichText)

        # Countdown label
        self._countdownLabel = QLabel(self)
        self._countdownLabel.setAlignment(Qt.AlignCenter)
        self._countdownLabel.setFont(QFont("Arial", 14))
        self._countdownLabel.setText("")

        layout = QVBoxLayout(self)
        layout.addWidget(self._progressLabel)
        layout.addWidget(self._modeLabel)
        layout.addWidget(self._label)
        layout.addWidget(self._countdownLabel)
        self.setLayout(layout)

        self._qColor = QColor("black" if detectTheme() == "light" else "white")
        self._label.setStyleSheet(f"color: {self._qColor.name()};")
        self._modeLabel.setStyleSheet(f"color: {self._qColor.name()};")
        self._countdownLabel.setStyleSheet(f"color: {self._qColor.name()};")
        # Muted relative to the sentence text.
        self._progressLabel.setStyleSheet("color: gray;")

        # Countdown state
        self._countdownTimer: QTimer | None = None
        self._endTimeMs: int = 0  # absolute end time for current sentence/rest

        self.destroyed.connect(self.deleteLater)

    # ---------- Countdown implementation (100 ms, drift-free) ----------

    def _startCountdown(self, duration_ms: int) -> None:
        """Start or restart the countdown display for the given duration."""
        self._stopCountdown()

        # Absolute end time in ms since epoch
        now_ms = QDateTime.currentMSecsSinceEpoch()
        self._endTimeMs = now_ms + duration_ms

        # Initial update
        self._updateCountdownLabel()

        self._countdownTimer = QTimer(self)
        self._countdownTimer.setInterval(100)  # 100 ms resolution
        self._countdownTimer.timeout.connect(self._tickCountdown)
        self._countdownTimer.start()

    def _tickCountdown(self) -> None:
        """Timer tick: recompute remaining time based on wall clock to avoid drift."""
        remaining_ms = self._endTimeMs - QDateTime.currentMSecsSinceEpoch()
        if remaining_ms <= 0:
            self._countdownLabel.setText("0.0 s remaining")
            self._stopCountdown()
            return

        self._updateCountdownLabel(remaining_ms)

    def _updateCountdownLabel(self, remaining_ms: int | None = None) -> None:
        if remaining_ms is None:
            remaining_ms = self._endTimeMs - QDateTime.currentMSecsSinceEpoch()
        if remaining_ms < 0:
            remaining_ms = 0
        seconds = remaining_ms / 1000.0
        # 1 decimal place (works well with 100 ms updates)
        self._countdownLabel.setText(f"{seconds:.1f} s remaining")

    def _stopCountdown(self) -> None:
        """Stop the countdown and clear the label."""
        if self._countdownTimer is not None:
            self._countdownTimer.stop()
            self._countdownTimer.deleteLater()
            self._countdownTimer = None
        self._countdownLabel.setText("")
        self._endTimeMs = 0

    # ---------- Existing text display / highlighting ----------

    def displaySentence(self, sentence: str, duration_ms: int, is_voiced: bool = True) -> None:
        """Highlight words with timing based on word length relative to total characters. Show mode label."""
        mode_text = "VOICED" if is_voiced else "SILENT"
        self._modeLabel.setText(f"<span style='font-size:20px;'>{mode_text}</span>")
        words = sentence.split()
        total_chars = sum(len(w) for w in words)
        if total_chars == 0:
            return
        self._words = words
        self._char_counts = [len(w) for w in words]
        self._current_word_idx = 0
        self._duration_ms = duration_ms
        self._computeIntervals(total_chars)
        self._updateLabel()
        try:
            self._wordTimer.stop()
        except AttributeError:
            pass
        self._wordTimer = QTimer(self)
        self._wordTimer.setInterval(self._intervals[0])
        self._wordTimer.timeout.connect(self._advanceWord)
        self._wordTimer.start()

        # Start countdown for this sentence
        self._startCountdown(duration_ms)

    def _computeIntervals(self, total_chars: int) -> None:
        """Compute interval for each word proportional to its length."""
        self._intervals = []
        for count in self._char_counts:
            interval = math.floor(self._duration_ms * (count / total_chars))
            # Ensure each interval at least 1 ms
            self._intervals.append(max(interval, 1))
        # Adjust last interval to fill any rounding gap
        sum_intervals = sum(self._intervals)
        if sum_intervals < self._duration_ms:
            self._intervals[-1] += self._duration_ms - sum_intervals

    def _updateLabel(self) -> None:
        """Update the QLabel HTML to highlight the current word."""
        highlighted = []
        for idx, w in enumerate(self._words):
            if idx == self._current_word_idx:
                # Currently not using visual highlight; could wrap in span if desired.
                highlighted.append(w)
            else:
                highlighted.append(w)
        html = " ".join(highlighted)
        self._label.setText(html)

    def _advanceWord(self) -> None:
        self._current_word_idx += 1
        if self._current_word_idx >= len(self._words):
            self._wordTimer.stop()
            return
        self._updateLabel()
        self._wordTimer.setInterval(self._intervals[self._current_word_idx])

    def setProgress(self, text: str) -> None:
        """Set the small progress caption (e.g. "(12/68)"). Empty string hides it."""
        self._progressLabel.setText(text or "")

    def displayStart(self, text: str) -> None:
        """Display a plain start text centered."""
        self._label.setText(
            f"<span style='font-size: 32px; font-weight: bold;'>{text}</span>"
        )
        self._modeLabel.setText("")
        self._progressLabel.setText("")
        self._stopCountdown()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.widgetClosed.emit()
        self._stopCountdown()
        event.accept()


class _TeleprompterConfigWidget(QWidget, Ui_TeleprompterConfigWidget):
    """
    Configuration widget to load teleprompter JSON.

    UI should contain:
    - QGroupBox teleprompterGroupBox (checkbox)
    - QPushButton browseTeleprompterConfigButton
    - QLabel teleprompterConfigPathLabel
    """

    def __init__(self) -> None:
        super().__init__()
        self.setupUi(self)
        self._config = {}

        self.teleprompterGroupBox.clicked.connect(self._checkHandler)
        self.browseTeleprompterConfigButton.clicked.connect(self._browseConfig)
        self.destroyed.connect(self.deleteLater)

    @property
    def config(self) -> dict:
        return self._config

    def _browseConfig(self) -> None:
        filePath, _ = QFileDialog.getOpenFileName(
            self,
            "Load Teleprompter JSON",
            filter="*.json",
        )
        if filePath:
            config, err = _loadTeleprompterConfig(filePath)
            if config is None:
                QMessageBox.critical(self, "Invalid JSON", err)
                return
            self._config = config
            self.teleprompterConfigPathLabel.setText(filePath)

    def _checkHandler(self, checked: bool) -> None:
        if not checked:
            self.parentController._stopTeleprompter()


class TeleprompterController(QObject):
    """
    Controller for the teleprompter. On streaming start, displays a START screen,
    then iterates through sentences, calls the widget to highlight words for each sentence,
    then moves to next.

    Attributes
    ----------
    _timer: QTimer
        Timer to advance to the next sentence.
    _sentences: list[str]
        List of sentences loaded from JSON.
    _durations: list[int]
        Per-sentence durations in ms, parallel to _sentences.
    _labels: list[str]
        Per-sentence progress captions, parallel to _sentences.
    _index: int
        Current sentence index.
    _streamingControllers: dict of str: StreamingController
        References to all streaming controllers for setTrigger calls.
    """

    def __init__(self) -> None:
        super().__init__()
        self._confWidget = _TeleprompterConfigWidget()
        self._confWidget.parentController = self

        self._teleWidget = _TeleprompterWidget()
        self._teleWidget.widgetClosed.connect(self._stopTeleprompter)
        self._teleWidget.restFinished.connect(self._onRestFinished)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._showNextSentence)

        self._sentences: list[str] = []
        self._durations: list[int] = []
        self._labels: list[str] = []
        self._defaultDuration = 0
        self._durationStart = 0
        self._durationRest = 0
        self._index = 0
        self._streamingControllers: dict[str, object] = {}
        self._voicedRepeats = 1
        self._silentRepeats = 1
        self._currentVoiced = 0
        self._currentSilent = 0
        self._isVoiced = True
        self._pendingRest = False

    def subscribe(self, mainController: MainController, mainWin: MainWindow) -> None:
        mainWin.moduleContainer.layout().addWidget(self._confWidget)
        mainController.streamingStarted.connect(self._startTeleprompter)
        mainController.streamingStopped.connect(self._stopTeleprompter)
        mainController.appClosed.connect(self._stopTeleprompter)
        self._streamingControllers = mainController.streamingControllers

    def unsubscribe(self, mainController: MainController, mainWin: MainWindow) -> None:
        mainWin.moduleContainer.layout().removeWidget(self._confWidget)
        self._confWidget.deleteLater()
        mainController.streamingStopped.disconnect(self._stopTeleprompter)
        mainController.appClosed.disconnect(self._stopTeleprompter)

    # ---------- Helpers ----------

    def _getCurrentDuration(self) -> int:
        """Return duration (ms) for the current sentence index."""
        if 0 <= self._index < len(self._durations):
            return self._durations[self._index]
        # Fallback to default if something went out of sync
        return self._defaultDuration or 1000

    def _getCurrentLabel(self) -> str:
        """Return the progress caption for the current sentence index."""
        if 0 <= self._index < len(self._labels):
            return self._labels[self._index]
        return ""

    # ---------- Teleprompter flow ----------

    def _startTeleprompter(self) -> None:
        if not self._confWidget.teleprompterGroupBox.isChecked() or not self._confWidget.config:
            return
        config = self._confWidget.config

        # Config from loader is already normalized:
        # - "sentences": list[str]
        # - "durations": list[int]
        self._sentences = config["sentences"]
        self._durations = config.get("durations", [])
        self._labels = config.get("labels", [])
        self._defaultDuration = config["durationPerSentence"]

        if len(self._labels) != len(self._sentences):
            # Safety: regenerate captions if missing or mismatched.
            _logger.warning("Labels missing or mismatched; regenerating as (i/n).")
            n = len(self._sentences)
            self._labels = [f"({i}/{n})" for i in range(1, n + 1)]

        if not self._durations or len(self._durations) != len(self._sentences):
            # Safety: rebuild durations if somehow missing or mismatched
            _logger.warning(
                "Durations missing or mismatched; rebuilding from durationPerSentence."
            )
            self._durations = [self._defaultDuration] * len(self._sentences)

        self._durationStart = config["durationStart"]
        self._durationRest = config["durationRest"]
        self._index = 0
        self._voicedRepeats = config.get("numberofRepeatsVoiced", 1)
        self._silentRepeats = config.get("numberofRepeatsSilent", 1)
        self._currentVoiced = 0
        self._currentSilent = 0
        self._isVoiced = True
        self._pendingRest = False

        for ctrl in self._streamingControllers.values():
            ctrl.setTrigger(0)

        # Show START screen
        self._teleWidget.displayStart("START")
        self._teleWidget.show()
        QTimer.singleShot(self._durationStart, self._beginSentences)

    def _beginSentences(self) -> None:
        # After start duration, show first sentence (voiced)
        if not self._sentences:
            self._stopTeleprompter()
            return

        self._currentVoiced = 1
        self._currentSilent = 0
        self._isVoiced = True

        duration = self._getCurrentDuration()

        # Encode trigger: (sentence_index+1)*1000 + repetition*10 + (1 if voiced else 0)
        trigger_value = (self._index + 1) * 1000 + self._currentVoiced * 10 + 1
        for ctrl in self._streamingControllers.values():
            ctrl.setTrigger(trigger_value)

        self._teleWidget.setProgress(self._getCurrentLabel())
        self._teleWidget.displaySentence(
            self._sentences[self._index],
            duration,
            is_voiced=True,
        )
        self._timer.start(duration)

    def _showNextSentence(self) -> None:
        # Handle voiced and silent repeats for each sentence, with rest in between
        if self._pendingRest:
            # Just finished a rest, continue with the next repetition
            self._pendingRest = False
            duration = self._getCurrentDuration()

            if self._isVoiced:
                trigger_value = (self._index + 1) * 1000 + self._currentVoiced * 10 + 1
                for ctrl in self._streamingControllers.values():
                    ctrl.setTrigger(trigger_value)
                self._teleWidget.setProgress(self._getCurrentLabel())
                self._teleWidget.displaySentence(
                    self._sentences[self._index],
                    duration,
                    is_voiced=True,
                )
                self._timer.start(duration)
            else:
                trigger_value = (self._index + 1) * 1000 + self._currentSilent * 10 + 0
                for ctrl in self._streamingControllers.values():
                    ctrl.setTrigger(trigger_value)
                self._teleWidget.setProgress(self._getCurrentLabel())
                self._teleWidget.displaySentence(
                    self._sentences[self._index],
                    duration,
                    is_voiced=False,
                )
                self._timer.start(duration)
            return

        if self._isVoiced:
            # We are in a voiced repetition block for the current sentence
            if self._currentVoiced < self._voicedRepeats:
                # Insert rest before next voiced repetition
                self._pendingRest = True
                self._currentVoiced += 1
                for ctrl in self._streamingControllers.values():
                    ctrl.setTrigger(-999)  # Special trigger for rest
                self._teleWidget.displayRest(self._durationRest)
                return
            else:
                # Finished all voiced repeats for this sentence
                if self._silentRepeats > 0:
                    # We DO want silent repeats: switch to silent mode
                    self._isVoiced = False
                    self._currentSilent = 1
                    # Insert rest before first silent repetition
                    self._pendingRest = True
                    for ctrl in self._streamingControllers.values():
                        ctrl.setTrigger(-999)
                    self._teleWidget.displayRest(self._durationRest)
                    return
                else:
                    # No silent repeats configured: move directly to next sentence
                    self._isVoiced = True
                    self._currentVoiced = 1
                    self._index += 1
                    if self._index >= len(self._sentences):
                        self._stopTeleprompter()
                        return
                    # Insert rest before first voiced repetition of next sentence
                    self._pendingRest = True
                    for ctrl in self._streamingControllers.values():
                        ctrl.setTrigger(-999)
                    self._teleWidget.displayRest(self._durationRest)
                    return
        else:
            # We are in a silent repetition block for the current sentence
            if self._currentSilent < self._silentRepeats:
                # Insert rest before next silent repetition
                self._pendingRest = True
                self._currentSilent += 1
                for ctrl in self._streamingControllers.values():
                    ctrl.setTrigger(-999)
                self._teleWidget.displayRest(self._durationRest)
                return
            else:
                # Finished all silent repeats; move to next sentence and back to voiced
                self._isVoiced = True
                self._currentVoiced = 1
                self._index += 1
                if self._index >= len(self._sentences):
                    self._stopTeleprompter()
                    return
                # Insert rest before first voiced repetition of next sentence
                self._pendingRest = True
                for ctrl in self._streamingControllers.values():
                    ctrl.setTrigger(-999)
                self._teleWidget.displayRest(self._durationRest)
                return

    def _onRestFinished(self) -> None:
        self._showNextSentence()

    def _stopTeleprompter(self) -> None:
        if self._teleWidget.isVisible():
            self._teleWidget.close()
        self._timer.stop()
        for ctrl in self._streamingControllers.values():
            ctrl.setTrigger(0)
        self._sentences = []
        self._durations = []
        self._labels = []
        self._index = 0
