"""
Training features computed by the live decoder's own code (live_features.py).

compute_envelopes (features.py) rebuilds the features offline from the aligned EMG: it
restarts the filters after every headset gap and repeats the previous window over a gap.
The live decoder (live_features.LiveFeatures) does something else: it skips the first
packet, fills dropouts by interpolation in raw units, replaces corrupt samples after a
gap, and runs one filter state through the whole stream. The headset drops samples in
every session, so a model trained on compute_envelopes sees slightly different inputs
from the ones it gets live.

live_envelopes() feeds the recorded .bio packets, in order, through LiveFeatures,
calibrating when the START screen ends (as the controller does), and returns an
Envelopes whose windows, times and labels line up with the aligned session. `x` holds the
exact decoder inputs the live code produced (before the checkpoint's standardization),
and analysis.decoder_quickstart.logInputs returns them unchanged, so the decoder is
trained on what it will see live.

    env = live_envelopes("Data/aligned/subject0_<stamp>_aligned.npz", drop_channels=[2, 6, 7],
                         ratios=True, level_input=True)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from analysis.features import Envelopes, phaseDropFraction  # noqa: E402
from biogui.modules.center_out.live_features import LiveFeatures  # noqa: E402


@dataclass
class LiveEnvelopes(Envelopes):
    """Envelopes from the live code; `x` = the decoder inputs it produced, (nWin, nIn)."""

    x: np.ndarray | None = None
    spec: dict | None = None
    stats: dict | None = None


def sessionFolder(alignedPath: str, sessionsDir: str | Path = REPO / "sessions") -> Path:
    """sessions/<subject>/<stamp> for Data/aligned/<subject>_<stamp>_aligned.npz."""
    meta = json.loads(str(np.load(alignedPath)["meta"]))
    return Path(sessionsDir) / meta["subject"] / meta["stamp"]


def live_envelopes(
    aligned_path: str,
    drop_channels=(),
    win_s: float = 0.2,
    step_s: float = 0.05,
    highpass_hz: float = 20.0,
    notch_hz: float = 60.0,
    n_harmonics: int = 8,
    lowpass_hz: float | None = None,
    level_tau_s: float = 30.0,
    ratios: bool = False,
    level_input: bool = False,
    max_phase_drop: float = 0.1,
    bio_path: str | None = None,
    bands=(),
    td_features=(),
    fixed_level: float | None = None,
) -> LiveEnvelopes:
    """
    Run the recorded packets through LiveFeatures. Windows before calibration (the START
    screen) produce no input and are left out, as live. rms is the live RMS divided by the
    live global scale; x is log(rms / running level), with ratios / level_input as asked.
    fixed_level (raw RMS): the level held there instead of the running average, as the closed loop's
    decoder.fixedLevel does (tools/calibration_level.py).
    """
    from align_session import findSessionFiles
    from check_trigger_alignment import readBio
    from train_placeholder_decoder import packets

    d = np.load(aligned_path)
    meta = json.loads(str(d["meta"]))
    if bio_path is None:
        bio_path = findSessionFiles(str(sessionFolder(aligned_path)))[2]
    bio = readBio(bio_path)
    nCh = bio["signals"]["emg"]["nCh"]
    keep = [c for c in range(nCh) if c not in set(drop_channels)]
    fs = float(meta["fs_estimated"])
    spec = {"fs": fs, "win_s": win_s, "step_s": step_s, "highpass_hz": highpass_hz, "lowpass_hz": lowpass_hz,
            "notch_hz": notch_hz, "n_harmonics": n_harmonics, "level_tau_s": level_tau_s,
            "log_inputs": True, "ratios": ratios, "level_input": level_input,
            "bands": [list(b) for b in bands], "td_features": list(td_features), "fixed_level": fixed_level}
    live = LiveFeatures(keep, spec)

    # Calibration ends with the START screen, on the task clock (segment_times rows: kind, ..., start, end)
    seg = d["segment_times"]
    startEnd = seg[seg[:, 0] == 1][:, 5].max() - meta["taskStart_wall_s"] if (seg[:, 0] == 1).any() else 0.0
    offset, wall0 = meta["headset_to_host_offset_s"], meta["taskStart_wall_s"]
    toTask = lambda us: us / 1e6 + offset - wall0  # noqa: E731

    X, R, T = [], [], []
    for emg, ts, _ in packets(bio):
        if toTask(float(ts[0, 0])) >= startEnd:
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                X.append(w.x)
                R.append(w.rms)
                T.append(toTask(w.device_ts_us))
    X, R, T = np.array(X), np.array(R), np.array(T)

    # Keep the windows that end inside the task
    t = d["t_task"]
    inTask = d["kind"] > 0
    m = (T >= t[inTask][0]) & (T <= t[inTask][-1])
    X, R, T = X[m], R[m], T[m]
    idx = np.clip(np.searchsorted(t, T), 0, len(t) - 1)
    kind, trial, target, phase = (d[k][idx] for k in ("kind", "trial", "target", "phase"))
    sampleSeg, dropFrac = phaseDropFraction(t, d["kind"], d["trial"], d["phase"], fs)
    return LiveEnvelopes(
        rms=R / live.scale, t_task=T, kind=kind, trial=trial, target=target, phase=phase, channels=keep,
        scale=live.scale, fs=fs, win_s=win_s, step_s=step_s, _t_samples=t,
        _planned=np.column_stack([d["planned_x"], d["planned_y"]]), dropped=dropFrac[sampleSeg[idx]] > max_phase_drop,
        x=X, spec=spec, stats=dict(live.stats),
    )


def featureSpec(env) -> dict:
    """The 'features' entry of a checkpoint for these envelopes (what decoder.py rebuilds live)."""
    s = env.spec
    return {"fs": s["fs"], "win_s": s["win_s"], "step_s": s["step_s"], "running_level_tau_s": s["level_tau_s"],
            "log": True, "highpass_hz": s["highpass_hz"], "lowpass_hz": s["lowpass_hz"], "notch_hz": s["notch_hz"],
            "n_harmonics": s["n_harmonics"], "ratios": s["ratios"], "level_input": s["level_input"],
            "bands": s.get("bands", []), "td_features": s.get("td_features", []), "source": "live"}


def checkpoint_envelopes(aligned_path: str, f: dict, causal: bool = True):
    """
    Envelopes for a checkpoint's 'features' settings: built by the live code unless the
    checkpoint says source 'offline' (older checkpoints have no source; they get live
    features too, since that is what they meet when deployed).
    """
    if f.get("source", "live") == "live":
        return live_envelopes(aligned_path, f["drop_channels"], win_s=f["win_s"], step_s=f["step_s"],
                              highpass_hz=f.get("highpass_hz", 20.0), n_harmonics=f.get("n_harmonics", 8),
                              lowpass_hz=f.get("lowpass_hz"), level_tau_s=f.get("running_level_tau_s", 30.0),
                              ratios=f.get("ratios", False), level_input=f.get("level_input", False),
                              bands=f.get("bands", []), td_features=f.get("td_features", []),
                              fixed_level=f.get("fixed_level"))
    from analysis.features import compute_envelopes
    return compute_envelopes(aligned_path, f["drop_channels"], win_s=f["win_s"], step_s=f["step_s"], causal=causal,
                             highpass_hz=f.get("highpass_hz", 20.0), n_harmonics=f.get("n_harmonics", 8),
                             lowpass_hz=f.get("lowpass_hz"))
