"""
Causal EMG features for live decoding, one packet at a time.

The same class builds the training features (tools/train_placeholder_decoder.py) and
the live ones, so a decoder always sees what it was trained on, however the EMG is
cut into packets.

Each packet (raw, as written to the .bio):
1. the GAPWatch's first packet after a start is garbage and is skipped;
2. dropouts, found from the headset's block timestamps, are filled by per-channel
   linear interpolation in raw units, along with any corrupt samples right after them
   (same rules as biogui_realtime's GapFiller), so the filters and windows stay on
   the true time base;
3. forward-only high-pass, optional low-pass, and 60 Hz-harmonic notches;
4. RMS over the last `win_s`, every `step_s`;
5. one global scale: the median RMS over all kept channels during calibration (the
   START screen), and one running level: an exponential average of the mean envelope.
   Both divide all channels alike, so relative channel amplitude is kept;
6. optionally ("ratios", with "log_inputs"): after the log, subtract the mean over
   channels, so the input is each channel relative to all of them and overall
   loudness drops out ("fixed_level" holds the level at a value measured on a calibration,
   tools/calibration_level.py, instead of the running average); with "level_input" too, that mean is appended as one more
   input, so loudness (e.g. a jaw clench) is kept, apart from the pattern;
7. optionally ("bands", with "log_inputs"): for each [low, high] band, the filtered EMG
   is band-passed too, and log(band RMS / full RMS) of every channel is appended: the
   shape of each channel's spectrum, which overall amplitude does not change;
8. optionally ("td_features", with "log_inputs"): classic time-domain EMG features of each
   channel's filtered window, appended per channel in the order given: "mav" (mean
   absolute value), "ll" (line length: mean absolute sample-to-sample change), "energy"
   (sum of squares; its log is 2 log RMS plus a constant, so it repeats the RMS input) and
   "zc" (zero crossings per second / 100). The amplitude ones are normalized like the RMS
   (log, over the global scale and running level; with "ratios", minus their mean over
   channels); "zc" is not logged.

Pure Python + numpy/scipy, no Qt.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

SAMPLES_PER_BLOCK = 5  # GAPWatch: one counter/timestamp per 5 EMG samples
MIN_CALIBRATION_WINDOWS = 20  # ~1 s at the default step
GLITCH_THRESHOLD = 300.0  # raw units; real EMG steps are far smaller, corrupt samples ~1000
MAX_FILL_US = 1_000_000  # longer dropouts are not filled

DEFAULT_SPEC = {
    "fs": 1994.0,  # the GAPWatch's real rate (nominal 2000 Hz); fixes the filters and window lengths
    "win_s": 0.2,
    "step_s": 0.05,
    "highpass_hz": 20.0,
    "lowpass_hz": None,  # optional 4th-order low-pass
    "notch_hz": 60.0,
    "n_harmonics": 8,
    "level_tau_s": 30.0,
    "fixed_level": None,  # raw RMS (mean over kept channels): hold the level here instead of the running average
    "history": 0,  # previous windows stacked after the current one
    "log_inputs": False,  # log of the normalized envelopes (e.g. for an MLP)
    "ratios": False,  # with log_inputs: subtract the mean over channels (log of channel / geometric mean)
    "level_input": False,  # with ratios: append the subtracted mean (overall log level) as one more input
    "bands": [],  # with log_inputs: [[low_hz, high_hz], ...]; appends log(band RMS / RMS) per channel and band
    "td_features": [],  # with log_inputs: any of "mav", "ll", "energy", "zc"; appended per channel
    "input_mean": 0.0,  # ONE mean and ONE std over all channels, applied after the log
    "input_std": 1.0,
}


@dataclass
class LiveWindow:
    """One completed window."""

    device_ts_us: float  # headset time of the window's last sample
    rms: np.ndarray  # (nKept,) raw RMS
    x: np.ndarray | None  # decoder input, None until calibrated


class LiveFeatures:
    """
    Parameters
    ----------
    channels : list of int
        Channels to keep (original zero-based indices).
    spec : dict
        Overrides of DEFAULT_SPEC.
    """

    def __init__(self, channels: list[int], spec: dict | None = None) -> None:
        unknown = set(spec or {}) - set(DEFAULT_SPEC)
        if unknown:
            raise ValueError(f"unknown feature settings: {sorted(unknown)}")
        self.spec = {**DEFAULT_SPEC, **(spec or {})}
        self.channels = list(channels)
        fs = self.spec["fs"]
        self._winN = int(round(self.spec["win_s"] * fs))
        self._stepN = int(round(self.spec["step_s"] * fs))

        if self.spec["ratios"] and not self.spec["log_inputs"]:
            raise ValueError("channel ratios need log_inputs")
        if self.spec["level_input"] and not self.spec["ratios"]:
            raise ValueError("level_input needs ratios")
        sections = [butter(4, self.spec["highpass_hz"], btype="highpass", fs=fs, output="sos")]
        if self.spec["lowpass_hz"]:
            sections.append(butter(4, self.spec["lowpass_hz"], btype="lowpass", fs=fs, output="sos"))
        for h in range(1, self.spec["n_harmonics"] + 1):
            f0 = self.spec["notch_hz"] * h
            if f0 < fs / 2 - 1:
                sections.append(tf2sos(*iirnotch(f0, Q=30, fs=fs)))
        self._sos = np.vstack(sections)
        self._zi = None
        self._bands = [tuple(map(float, b)) for b in self.spec["bands"]]
        if self._bands and not self.spec["log_inputs"]:
            raise ValueError("bands need log_inputs")
        self._bandSos = [butter(4, b, btype="bandpass", fs=fs, output="sos") for b in self._bands]
        self._bandZi = None
        self._td = list(self.spec["td_features"])
        if set(self._td) - {"mav", "ll", "energy", "zc"}:
            raise ValueError(f"unknown time-domain features: {sorted(set(self._td) - {'mav', 'll', 'energy', 'zc'})}")
        if self._td and not self.spec["log_inputs"]:
            raise ValueError("td_features need log_inputs")

        self._packets = 0
        self._period = None  # us per block
        self._prevTs = None  # headset time of the last block received
        self._prevSample = None  # last raw sample received (all kept channels)

        self._sq = np.zeros((0, len(self.channels) * (1 + len(self._bands))))  # squared filtered samples not yet out of the window
        self._ts = np.zeros(0)  # their headset times
        self._raw = np.zeros((0, len(self.channels)))  # filtered samples, for td_features
        self._total = 0  # samples through the filters so far

        self._calib: list[np.ndarray] = []
        self._finishRequested = False
        self.scale: float | None = None
        self._level: float | None = None
        self._history: list[np.ndarray] = []

        self.stats = {"packets": 0, "skipped_first": 0, "gaps": 0, "filled_samples": 0, "corrupt_replaced": 0,
                      "unfilled_gaps": 0, "windows": 0}

    @property
    def calibrated(self) -> bool:
        return self.scale is not None

    @property
    def inputSize(self) -> int:
        nCh = len(self.channels)
        return (nCh * (1 + len(self._bands) + len(self._td)) + bool(self.spec["level_input"])) * (self.spec["history"] + 1)

    def finishCalibration(self) -> None:
        """Call when the START screen ends; takes effect once enough windows have arrived."""
        self._finishRequested = True
        self._tryFinishCalibration()

    def _tryFinishCalibration(self) -> None:
        if self.calibrated or not self._finishRequested or len(self._calib) < MIN_CALIBRATION_WINDOWS:
            return
        rms = np.array(self._calib)
        self.scale = float(np.median(rms))
        self._level = float((rms / self.scale).mean())
        if self.spec["fixed_level"] is not None:
            self._level = float(self.spec["fixed_level"]) / self.scale
        self._calib = []

    def setFixedLevel(self, rawLevel: float | None) -> None:
        """Hold the level at rawLevel (raw RMS, mean over kept channels) instead of averaging; before calibration."""
        if rawLevel is not None and not rawLevel > 0:
            raise ValueError("the fixed level must be positive")
        if self.calibrated:
            raise ValueError("set the fixed level before calibration")
        self.spec["fixed_level"] = None if rawLevel is None else float(rawLevel)

    @property
    def rawLevel(self) -> float | None:
        """The current level in raw RMS units (scale x level), or None before calibration."""
        return None if self._level is None else self.scale * self._level

    # ---------- Dropouts ----------

    def _fill(self, emg: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Samples and their headset times, with dropouts interpolated."""
        spf = SAMPLES_PER_BLOCK
        d = np.diff(ts)
        if len(d):
            med = float(np.median(d))
            self._period = med if self._period is None else 0.9 * self._period + 0.1 * med
        P = self._period if self._period is not None else 2507.0

        sampleTs = np.repeat(ts, spf) + np.tile(np.arange(spf), len(ts)) * P / spf
        events = []  # (first sample after the gap, missing microseconds, last good sample)
        if self._prevTs is not None and ts[0] - self._prevTs > 1.5 * P:
            events.append((0, ts[0] - self._prevTs - P, self._prevSample))
        for i in np.flatnonzero(d > 1.5 * P):
            cut = (int(i) + 1) * spf
            events.append((cut, d[i] - P, emg[cut - 1]))

        if events:
            pieces, tsPieces, start = [], [], 0
            for cut, missUs, ref in events:
                pieces.append(emg[start:cut])
                tsPieces.append(sampleTs[start:cut])
                self.stats["gaps"] += 1
                k = 0
                while k < 2 * spf and cut + k < len(emg) - 1 and np.abs(emg[cut + k] - ref).max() > GLITCH_THRESHOLD:
                    k += 1
                self.stats["corrupt_replaced"] += k
                if missUs > MAX_FILL_US:
                    self.stats["unfilled_gaps"] += 1
                    n = 0
                else:
                    n = int(round(missUs / P)) * spf
                if n + k > 0:
                    w = (np.arange(1, n + k + 1) / (n + k + 1))[:, None]
                    pieces.append(ref[None, :] * (1 - w) + emg[cut + k][None, :] * w)
                    t0 = (self._prevTs + P - P / spf) if cut == 0 else sampleTs[cut - 1]
                    tsPieces.append(t0 + (sampleTs[cut + k] - t0) * w[:, 0])
                    self.stats["filled_samples"] += n + k
                start = cut + k
            pieces.append(emg[start:])
            tsPieces.append(sampleTs[start:])
            emg, sampleTs = np.vstack(pieces), np.concatenate(tsPieces)

        self._prevTs = float(ts[-1])
        self._prevSample = emg[-1].copy()
        return emg, sampleTs

    # ---------- Features ----------

    def _timeDomain(self, w: np.ndarray) -> dict:
        """Time-domain features of a window of filtered samples (nSamples, nCh)."""
        out = {}
        for name in self._td:
            if name == "mav":
                out[name] = np.abs(w).mean(axis=0)
            elif name == "ll":
                out[name] = np.abs(np.diff(w, axis=0)).mean(axis=0)
            elif name == "energy":
                out[name] = (w**2).sum(axis=0)
            else:  # zero crossings per second, / 100
                out[name] = (np.signbit(w[1:]) != np.signbit(w[:-1])).sum(axis=0) / (len(w) / self.spec["fs"]) / 100
        return out

    def _input(self, rms: np.ndarray, bandRms: np.ndarray | None = None, td: dict | None = None) -> np.ndarray | None:
        self._tryFinishCalibration()
        if not self.calibrated:
            self._calib.append(rms)
            self._tryFinishCalibration()
            return None
        env = rms / self.scale
        level0 = self._level
        current = env / self._level
        # The level only uses windows before this one, then takes this one in
        if self.spec["fixed_level"] is None:
            a = self.spec["step_s"] / self.spec["level_tau_s"]
            self._level = (1 - a) * self._level + a * float(env.mean())
        if self.spec["log_inputs"]:
            current = np.log(np.maximum(current, 1e-9))
            if self.spec["ratios"]:
                level = current.mean()
                current = current - level
                if self.spec["level_input"]:
                    current = np.append(current, level)
            if self._bands:
                shape = np.log(np.maximum(bandRms, 1e-9)) - np.log(np.maximum(rms, 1e-9))[None, :]
                current = np.concatenate([current, shape.ravel()])
            for name in self._td:
                if name == "zc":
                    v = td[name]
                else:
                    v = np.log(np.maximum(td[name], 1e-12)) - np.log(self.scale) - np.log(level0)
                    if self.spec["ratios"]:
                        v = v - v.mean()
                current = np.concatenate([current, v])
            current = (current - self.spec["input_mean"]) / self.spec["input_std"]
        n = self.spec["history"]
        previous = list(self._history)
        padded = previous + [previous[-1] if previous else current] * (n - len(previous))
        self._history = ([current] + previous)[:n]
        return np.concatenate([current] + padded) if n else current

    def process(self, emg: np.ndarray, ts: np.ndarray) -> list[LiveWindow]:
        """
        Parameters
        ----------
        emg : (nSamples, nChannels), all channels as recorded
        ts : headset timestamps in microseconds, one per block of 5 samples

        Returns the windows completed by this packet.
        """
        self.stats["packets"] += 1
        self._packets += 1
        ts = np.asarray(ts, dtype=np.float64).ravel()
        raw = np.asarray(emg, dtype=np.float64)[:, self.channels]
        if self._packets == 1:  # start-up garbage
            self.stats["skipped_first"] += 1
            self._prevTs = float(ts[-1])
            return []
        if self._prevSample is None:
            self._prevSample = raw[0].copy()

        raw, sampleTs = self._fill(raw, ts)
        if self._zi is None:
            self._zi = np.einsum("sk,c->skc", sosfilt_zi(self._sos), raw[0])  # settled on the first sample
        filt, self._zi = sosfilt(self._sos, raw, axis=0, zi=self._zi)
        nCh = filt.shape[1]
        if self._bands:
            if self._bandZi is None:
                self._bandZi = [np.einsum("sk,c->skc", sosfilt_zi(b), filt[0]) for b in self._bandSos]
            parts = [filt]
            for i, b in enumerate(self._bandSos):
                bf, self._bandZi[i] = sosfilt(b, filt, axis=0, zi=self._bandZi[i])
                parts.append(bf)
            filt = np.hstack(parts)  # (n, nCh * (1 + nBands)): full band first

        # A window ends at every multiple of the step, counted in samples since the start,
        # so the windows do not depend on how the EMG is cut into packets
        self._sq = np.vstack([self._sq, filt**2])
        if self._td:
            self._raw = np.vstack([self._raw, filt[:, :nCh]])
        self._ts = np.concatenate([self._ts, sampleTs])
        newTotal = self._total + len(filt)
        bufStart = newTotal - len(self._sq)
        out = []
        end = (self._total // self._stepN + 1) * self._stepN
        while end <= newTotal:
            if end >= self._winN:
                allRms = np.sqrt(self._sq[end - bufStart - self._winN : end - bufStart].mean(axis=0))
                rms = allRms[:nCh]
                bandRms = allRms[nCh:].reshape(len(self._bands), nCh) if self._bands else None
                td = self._timeDomain(self._raw[end - bufStart - self._winN : end - bufStart]) if self._td else None
                out.append(LiveWindow(float(self._ts[end - bufStart - 1]), rms, self._input(rms, bandRms, td)))
                self.stats["windows"] += 1
            end += self._stepN
        self._total = newTotal
        self._sq, self._ts = self._sq[-self._winN :], self._ts[-self._winN :]
        if self._td:
            self._raw = self._raw[-self._winN :]
        return out
