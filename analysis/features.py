"""
EMG envelope features from an aligned session (tools/align_session.py output).

Keeps the channels' relative amplitude: every channel gets the same filters and the
same window, and all channels are divided by ONE global scale (the median RMS over
all kept channels during the rests). Nothing is normalized per channel.

Steps:
1. high-pass (4th-order Butterworth, zero phase) and 60 Hz-harmonic notches, applied
   to each run of samples between headset gaps separately;
2. RMS in windows of `win_s` centred every `step_s` on the task clock (t_task); a
   window uses the samples whose time falls in it, so gaps simply contribute fewer
   samples;
3. labels: the planned cursor at (window centre - lag), i.e. the EMG at time t is
   paired with where the cursor was `lag` earlier (the subject tracks with a delay).

Headset drops: a window with no samples at all (inside a long gap) repeats the previous
window, so the log of its envelope stays finite. Phases that lost more than
`max_phase_drop` of their samples are marked in `dropped`; training and fine-tuning give
those windows no labels (they stay in the sequences as input context).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, sosfiltfilt, tf2sos

KIND_START, KIND_TRIAL, KIND_REST = 1, 2, 3


@dataclass
class Envelopes:
    """RMS envelopes on a regular time grid, plus what each window belongs to."""

    rms: np.ndarray  # (nWin, nKept), divided by the global scale
    t_task: np.ndarray  # (nWin,) window centres, s since task start
    kind: np.ndarray  # (nWin,) kind at the window centre (0 outside, 1 START, 2 trial, 3 rest)
    trial: np.ndarray  # (nWin,) 0 outside trials
    target: np.ndarray
    phase: np.ndarray
    channels: list[int]  # original channel index of each column
    scale: float  # global scale the raw RMS was divided by
    fs: float
    win_s: float
    step_s: float
    # for labels
    _t_samples: np.ndarray
    _planned: np.ndarray  # (nSamples, 2)
    # (nWin,) the window's phase (or START screen / rest) lost more than max_phase_drop of its samples
    dropped: np.ndarray | None = None

    def labels(self, lag_s: float) -> np.ndarray:
        """
        Planned cursor (x, y) at each window centre minus lag_s. A negative lag pairs the
        EMG with where the cursor is going to be. Before and after the task the cursor is
        at the centre, so times outside it get (0, 0).
        """
        tq = self.t_task - lag_s
        planned = np.nan_to_num(self._planned, nan=0.0)
        return np.column_stack([
            np.interp(tq, self._t_samples, planned[:, i], left=0.0, right=0.0) for i in (0, 1)
        ])

    @property
    def block(self) -> np.ndarray:
        """Block of 8 trials (0-based) each window belongs to; -1 outside trials."""
        return np.where(self.trial > 0, (self.trial - 1) // 8, -1)


def _filters(fs: float, highpass_hz: float, notch_hz: float, n_harmonics: int, lowpass_hz: float | None = None):
    """4th-order Butterworth high-pass, optional 4th-order low-pass, notches (Q 30) at harmonics below Nyquist."""
    sos = [butter(4, highpass_hz, btype="highpass", fs=fs, output="sos")]
    if lowpass_hz:
        sos.append(butter(4, lowpass_hz, btype="lowpass", fs=fs, output="sos"))
    for h in range(1, n_harmonics + 1):
        f0 = notch_hz * h
        if f0 < fs / 2 - 1:
            b, a = iirnotch(f0, Q=30, fs=fs)
            sos.append(tf2sos(b, a))
    return np.vstack(sos)


def phaseDropFraction(t: np.ndarray, kind: np.ndarray, trial: np.ndarray, phase: np.ndarray,
                      fs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    (segment of each sample, fraction of samples missing in each segment). A segment is a run of
    samples with the same (kind, trial, phase); it spans from its first sample to the next
    segment's first sample, so a gap counts towards the segment it starts in. Missing = 1 -
    samples present / (span x fs). Outside the task (kind 0) the fraction is 0.
    """
    key = np.column_stack([kind, trial, phase])
    change = np.r_[True, np.any(key[1:] != key[:-1], axis=1)]
    seg = np.cumsum(change) - 1
    starts = np.nonzero(change)[0]
    ends = np.r_[starts[1:], len(t)]
    tEnd = np.r_[t[starts[1:]], t[-1] + 1 / fs]
    span = (tEnd - t[starts]) * fs
    frac = np.clip(1 - (ends - starts) / np.maximum(span, 1), 0, 1)
    frac[kind[starts] == 0] = 0.0
    return seg, frac


def compute_envelopes(
    aligned_path: str,
    drop_channels: list[int] = (),
    win_s: float = 0.2,
    step_s: float = 0.05,
    highpass_hz: float = 20.0,
    notch_hz: float = 60.0,
    n_harmonics: int = 8,
    causal: bool = False,
    lowpass_hz: float | None = None,
    max_phase_drop: float = 0.1,
) -> Envelopes:
    """
    causal=False (offline): zero-phase filters, windows centred on their time, global
    scale from all rests. causal=True (as a live decoder would see it): filters run
    forward only, each window covers the win_s BEFORE its time, and the global scale
    comes from the START screen only (the first seconds of the session).
    lowpass_hz: optional low-pass cutoff (None: no low-pass).
    max_phase_drop: phases missing more than this fraction of their samples are marked in
    `dropped` (see the module docstring).
    """
    d = np.load(aligned_path)
    meta = json.loads(str(d["meta"]))
    fs = float(meta["fs_estimated"])
    nCh = d["emg"].shape[1]
    keep = [c for c in range(nCh) if c not in set(drop_channels)]
    emg = d["emg"][:, keep].astype(np.float64)
    t = d["t_task"]

    # 1. Filter each run between headset gaps
    sos = _filters(fs, highpass_hz, notch_hz, n_harmonics, lowpass_hz)
    bounds = [0] + [int(g[0]) for g in d["gaps"]] + [len(t)]
    filt = np.empty_like(emg)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a <= 100:
            filt[a:b] = 0.0
        elif causal:
            zi = np.einsum("sk,c->skc", sosfilt_zi(sos), emg[a])  # start settled on the first sample
            filt[a:b], _ = sosfilt(sos, emg[a:b], axis=0, zi=zi)
        else:
            filt[a:b] = sosfiltfilt(sos, emg[a:b], axis=0)

    # 2. RMS on a regular grid over the task, via cumulative sums of squares.
    #    A window's time is its centre (offline) or its end (causal).
    inTask = d["kind"] > 0
    before, after = (win_s, 0.0) if causal else (win_s / 2, win_s / 2)
    t0, t1 = t[inTask][0] + before, t[inTask][-1] - after
    centres = np.arange(t0, t1, step_s)
    csum = np.vstack([np.zeros((1, len(keep))), np.cumsum(filt**2, axis=0)])
    i0 = np.searchsorted(t, centres - before)
    i1 = np.searchsorted(t, centres + after, side="right" if causal else "left")
    n = np.maximum(i1 - i0, 1)
    rms = np.sqrt((csum[i1] - csum[i0]) / n[:, None])
    # Windows with no samples (inside a long gap) repeat the previous window
    # (and leading empty windows the first non-empty one)
    full = np.nonzero(i1 > i0)[0]
    if len(full) and len(full) < len(rms):
        rms = rms[full[np.clip(np.searchsorted(full, np.arange(len(rms)), side="right") - 1, 0, None)]]

    # Labels at the window times
    idx = np.clip(np.searchsorted(t, centres), 0, len(t) - 1)
    kind, trial, target, phase = (d[k][idx] for k in ("kind", "trial", "target", "phase"))
    sampleSeg, dropFrac = phaseDropFraction(t, d["kind"], d["trial"], d["phase"], fs)
    dropped = dropFrac[sampleSeg[idx]] > max_phase_drop

    # 3. One global scale for all channels: median RMS during rests (offline) or during
    #    the START screen (causal: only what a live decoder has seen before the trials)
    calib = rms[kind == (KIND_START if causal else KIND_REST)]
    scale = float(np.median(calib)) if len(calib) else float(np.median(rms))

    return Envelopes(
        rms=rms / scale, t_task=centres, kind=kind, trial=trial, target=target, phase=phase,
        channels=keep, scale=scale, fs=fs, win_s=win_s, step_s=step_s,
        _t_samples=t, _planned=np.column_stack([d["planned_x"], d["planned_y"]]), dropped=dropped,
    )
