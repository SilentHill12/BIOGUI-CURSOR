"""
Burst-timing relabel: velocity labels timed to the subject's own EMG bursts.

The scripted label has every reach start 0.5 s after the cue and last exactly the
scripted move duration. The subject's gesture starts later and is shorter and varies.
Here, for every reach (out) and return (back) of every trial:
1. activity = sum over channels of (offline envelope - rest level), clipped at 0;
2. baseline = median activity while holding the centre (phase 1) of that trial;
   peak = maximum inside the search window (out: cue to end of hold-target;
   back: start of move-back to 3.5 s later);
3. onset / offset = where activity crosses baseline + 30% of (peak - baseline)
   before / after the peak;
4. the minimum-jerk velocity profile is fitted between them: its own 30%-of-peak
   points (s = 0.163 and 0.837 of the movement) are placed on the onset and offset,
   which fixes its start and duration. Direction and distance stay the cued ones
   (out: towards the target; back: towards the centre).
Outside the fitted movements the label is zero velocity. A movement whose peak is
not clearly above baseline (< 2x) keeps its scripted timing.

Offline only (uses non-causal envelopes); it builds training labels, not features.
"""

from __future__ import annotations

import numpy as np

from analysis.features import KIND_REST, compute_envelopes

S_LO, S_HI = 0.163, 0.837  # where a min-jerk velocity crosses 30% of its peak
THRESH = 0.3


def minjerk_speed(s):
    """Velocity of a unit min-jerk move at fraction s of its duration (integrates to 1)."""
    s = np.clip(s, 0, 1)
    return 30 * s**2 * (1 - s) ** 2


def detect(tt, act, base, lo, hi):
    """Onset, offset and peak height of the burst inside [lo, hi), or None."""
    w = (tt >= lo) & (tt < hi)
    if w.sum() < 3:
        return None
    idx = np.nonzero(w)[0]
    k = idx[np.argmax(act[idx])]
    peak = act[k]
    if peak < 2 * max(base, 1e-9):
        return None
    th = base + THRESH * (peak - base)
    i = k
    while i > idx[0] and act[i - 1] >= th:
        i -= 1
    j = k
    while j < idx[-1] and act[j + 1] >= th:
        j += 1
    return tt[i], tt[j], peak


def burst_relabel(aligned_path, drop_channels=(), dt=0.001):
    """
    Returns (t_grid, v_grid, events): relabelled velocity (vx, vy) on a 1 ms grid of
    task time, and per-movement timing (scripted vs detected).
    """
    env = compute_envelopes(aligned_path, drop_channels, win_s=0.1, step_s=0.01, causal=False)
    rest = env.rms[env.kind == KIND_REST].mean(0)
    act = np.clip(env.rms - rest, 0, None).sum(1)
    tt = env.t_task

    d = np.load(aligned_path)
    seg = d["segment_times"]  # kind, trial, target, phase, start, end (host s)
    wall0 = d["t"][0] - d["t_task"][0]
    tGrid = np.arange(tt[0], tt[-1], dt)
    v = np.zeros((len(tGrid), 2))
    events = []
    trials = sorted(set(int(r[1]) for r in seg if r[0] == 2))
    for tr in trials:
        rows = {int(r[3]): r for r in seg if r[0] == 2 and int(r[1]) == tr}
        target = int(rows[1][2])
        # direction: from the planned path at the end of move-out
        endOut = rows[3][5] - wall0
        k = np.searchsorted(d["t_task"], endOut) - 1
        tx, ty = d["planned_x"][k], d["planned_y"][k]
        dist = np.hypot(tx, ty)
        u = np.array([tx, ty]) / dist
        hc = (tt >= rows[1][4] - wall0) & (tt < rows[1][5] - wall0)
        base = float(np.median(act[hc])) if hc.any() else float(np.median(act))
        moves = [
            ("out", +1, rows[2][4] - wall0, rows[4][5] - wall0, rows[3][4] - wall0, rows[3][5] - rows[3][4]),
            ("back", -1, rows[5][4] - wall0, rows[5][4] - wall0 + 3.5, rows[5][4] - wall0, rows[5][5] - rows[5][4]),
        ]
        prevEnd = -np.inf
        for name, sign, lo, hi, scriptStart, scriptDur in moves:
            found = detect(tt, act, base, max(lo, prevEnd), hi)
            if found is None:
                start, dur, ok = scriptStart, scriptDur, False
            else:
                on, off, _ = found
                dur = max((off - on) / (S_HI - S_LO), 0.2)
                start, ok = on - S_LO * dur, True
            prevEnd = start + dur
            g = (tGrid >= start) & (tGrid < start + dur)
            v[g] += sign * u * dist / dur * minjerk_speed((tGrid[g] - start) / dur)[:, None]
            events.append({"trial": tr, "target": target, "move": name, "detected": ok,
                           "scripted_start": float(scriptStart), "scripted_dur": float(scriptDur),
                           "start": float(start), "dur": float(dur)})
    return tGrid, v, events


def summarize(events):
    out = {}
    for name in ("out", "back"):
        ev = [e for e in events if e["move"] == name and e["detected"]]
        delay = np.array([e["start"] - e["scripted_start"] for e in ev])
        dur = np.array([e["dur"] for e in ev])
        out[name] = {
            "detected": f"{len(ev)} of {sum(e['move'] == name for e in events)}",
            "start_minus_scripted_ms": {"median": float(np.median(delay) * 1000),
                                         "p10": float(np.percentile(delay, 10) * 1000),
                                         "p90": float(np.percentile(delay, 90) * 1000)},
            "duration_ms": {"median": float(np.median(dur) * 1000), "p10": float(np.percentile(dur, 10) * 1000),
                            "p90": float(np.percentile(dur, 90) * 1000)},
        }
    return out
