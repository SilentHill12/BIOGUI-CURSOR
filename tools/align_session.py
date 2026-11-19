"""
Align a kept center-out session: EMG sample times, cursor and labels on one clock.

    python tools/align_session.py sessions/subject0/2026-10-29_14-51-18 [--out DIR]

Writes, to Data/aligned/ by default (git ignores it; the output can be rebuilt):
- <subject>_<stamp>_aligned.npz: one row per EMG sample (see OUTPUT below);
- <subject>_<stamp>_segments.csv: start/end of every start/trial-phase/rest segment;
- <subject>_<stamp>_alignment.json: how the times were built, and the checks.

EMG timing. BIOGUI stores each packet's arrival time on the host, and joins packets
end to end. Taken at face value that is wrong twice over: the GAPWatch samples at
about 1994 Hz, not its nominal 2000 Hz, and the rate wanders slowly during a session
(1993.6-1996.5 Hz in the first one, up to 70 ms off a constant rate); and blocks the
headset drops leave gaps that the joined data hides. So sample times come from the
headset instead: it sends a timestamp (us) and a counter for every block of 5 EMG
samples.
- The counter (and the timestamp step) gives each block's true index, gaps included.
- Block times are the timestamps with a 1 s running median (removes single-block
  jitter, keeps the slow rate changes); samples inside a block are interpolated.
- The headset clock is mapped to the host clock (time.time, the clock of the cursor
  log and session file) by a constant offset: the 1st percentile of (packet arrival
  - headset time of the packet's last sample). The two clocks run at the same rate
  (2.4 ms drift over the first session), so one constant suffices. The result is
  late by a small unknown constant (the fastest packet delivery, ~10 ms); the
  regression's lag search absorbs it with the display and tongue lags.

Do not label EMG samples from the .bio trigger channel directly: a trigger is
attached to a whole packet when it arrives, so the channel changes 4-285 ms (median
72 ms) BEFORE the samples it marks. Use the labels here instead.

Labels come from the session file's observed segment starts (when each phase first
appeared on screen). The displayed cursor is held from frame to frame, as on screen;
the planned cursor is recomputed exactly from the task's state machine.

OUTPUT arrays (N = number of EMG samples):
  emg        (N, nCh) int32   as recorded
  t          (N,)     float64 host Unix time of each sample (s)
  t_task     (N,)     float64 seconds since the task started (negative before)
  kind       (N,)     int8    0 outside the task, 1 START screen, 2 trial, 3 rest
  trial, target, phase (N,) int16, 0 outside trials
  trigger_bio (N,)    int32   the .bio trigger channel, per sample (as recorded)
  cursor_x, cursor_y  (N,)    displayed cursor (NaN outside the task)
  planned_x, planned_y (N,)   exact scripted path (NaN outside the task)
  target_x, target_y  (N,)    current trial's target (NaN outside trials and in idle trials)
  gaps       (G, 3)   int64   [sample index after the gap, missing samples, missing blocks]
  segment_times (S, 6) float64 [kind, trial, target, phase, start t, end t] per segment (host s)
  meta       ()       str     JSON: rates, offsets, file names
"""

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from biogui.modules.center_out.schedule import IDLE_TARGET, TrialSchedule  # noqa: E402
from biogui.modules.center_out.state_machine import CLENCH, TaskStateMachine  # noqa: E402
from check_trigger_alignment import readBio  # noqa: E402

from scipy.ndimage import median_filter  # noqa: E402

KIND_CODES = {"start": 1, "trial": 2, "rest": 3}
SAMPLES_PER_BLOCK = 5  # GAPWatch: one counter/timestamp per 5 EMG samples
SMOOTH_BLOCKS = 401  # ~1 s of blocks for the timestamp running median


def findSessionFiles(folder: str) -> tuple[str, str, str]:
    def one(pattern):
        hits = glob.glob(os.path.join(glob.escape(folder), pattern))
        if len(hits) != 1:
            sys.exit(f"expected one {pattern} in {folder}, found {len(hits)}")
        return hits[0]

    return one("*_cursor_session_*.json"), one("*_cursor_log_*.csv"), one("*.bio")


def blockIndex(counter: np.ndarray, devTs: np.ndarray, period: float) -> tuple[np.ndarray, list]:
    """
    True index of each 5-sample block, counting blocks the headset dropped.

    The step between blocks is the counter step (mod 256). Where it disagrees with
    the timestamp step (rounded to blocks), the timestamp wins; this covers the
    counter's first value, which reads 0.
    """
    cStep = np.diff(counter.astype(np.int64)) % 256
    tStep = np.rint(np.diff(devTs) / period).astype(np.int64)
    step = np.where(cStep == tStep, cStep, tStep)
    disagree = np.nonzero(cStep != tStep)[0]
    notes = [
        {"block": int(i + 1), "counterStep": int(cStep[i]), "timestampStep": int(tStep[i])}
        for i in disagree
    ]
    return np.concatenate([[0], np.cumsum(step)]), notes


def holdOnto(tSample: np.ndarray, tFrame: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Value of the last frame at or before each sample (NaN before the first frame)."""
    idx = np.searchsorted(tFrame, tSample, side="right") - 1
    out = np.full(tSample.shape, np.nan)
    ok = (idx >= 0) & (idx < len(tFrame))
    out[ok] = values[idx[ok]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="kept session folder, sessions/<subject>/<stamp>")
    parser.add_argument("--out", default=str(REPO / "Data" / "aligned"))
    args = parser.parse_args()

    folder = os.path.abspath(args.folder)
    subject, stamp = Path(folder).parent.name, Path(folder).name
    jsonPath, csvPath, bioPath = findSessionFiles(folder)
    with open(jsonPath, encoding="utf-8") as f:
        session = json.load(f)
    if session["config"]["source"] != "scripted":
        sys.exit("closed-loop sessions are not supported yet: this script assumes the scripted timeline and path")
    bio = readBio(bioPath)
    sigs = bio["signals"]
    emg = sigs["emg"]["data"]
    counter = sigs["counter"]["data"][:, 0]
    devTs = sigs["ts"]["data"][:, 0].astype(np.float64) / 1e6
    acq, trig = bio["acq_ts"], bio["trigger"]
    nSamp, nBlocks, nPackets = emg.shape[0], len(devTs), len(acq)
    if nSamp != nBlocks * SAMPLES_PER_BLOCK or nSamp % nPackets:
        sys.exit(f"unexpected layout: {nSamp} EMG samples, {nBlocks} blocks, {nPackets} packets")
    spp = nSamp // nPackets
    checks = {}

    # 1. True block index (gaps included) and smoothed headset time of every block
    nominalPeriod = SAMPLES_PER_BLOCK / sigs["emg"]["fs"]
    k, counterNotes = blockIndex(counter, devTs, nominalPeriod)
    slope, icpt = np.polyfit(k, devTs, 1)
    resid = (devTs - (slope * k + icpt)) * 1000
    fsEst = SAMPLES_PER_BLOCK / slope
    # The rate wanders slowly (resid is a smooth curve), so use the timestamps themselves,
    # with a 1 s running median to remove single-block jitter.
    residSmooth = median_filter(resid, size=SMOOTH_BLOCKS, mode="nearest")
    blockTime = slope * k + icpt + residSmooth / 1000
    localRate = SAMPLES_PER_BLOCK / np.diff(blockTime)[np.diff(k) == 1]
    localRate1s = np.convolve(localRate, np.ones(SMOOTH_BLOCKS) / SMOOTH_BLOCKS, mode="valid")
    gapBlocks = np.diff(k) - 1
    gapAt = np.nonzero(gapBlocks)[0] + 1
    gaps = np.array(
        [[i * SAMPLES_PER_BLOCK, gapBlocks[i - 1] * SAMPLES_PER_BLOCK, gapBlocks[i - 1]] for i in gapAt],
        dtype=np.int64,
    ).reshape(-1, 3)
    checks["headsetClock"] = {
        "constant_rate_fit_residual_max_abs_ms": float(np.abs(resid).max()),
        "jitter_around_1s_median_sd_ms": float((resid - residSmooth).std()),
        "local_rate_1s_Hz": {"min": float(localRate1s.min()), "max": float(localRate1s.max())},
    }

    # Each sample: interpolate between its block's time and the next block's (gaps included)
    sampleK = np.repeat(k, SAMPLES_PER_BLOCK) + np.tile(np.arange(SAMPLES_PER_BLOCK), nBlocks) / SAMPLES_PER_BLOCK
    kExt = np.append(k, k[-1] + 1)
    timeExt = np.append(blockTime, blockTime[-1] + (blockTime[-1] - blockTime[-2]))
    tDev = np.interp(sampleK, kExt, timeExt)

    # 2. Headset clock -> host clock
    lastInPacket = tDev[np.arange(1, nPackets + 1) * spp - 1]
    arrivalLag = acq - lastInPacket
    offset = float(np.percentile(arrivalLag, 1))
    t = tDev + offset
    early = int(np.sum(arrivalLag - offset < -0.005))
    checks["hostClock"] = {
        "arrival_minus_headset_ms": {
            "p1": offset * 1000,
            "median": float(np.median(arrivalLag) * 1000),
            "p99": float(np.percentile(arrivalLag, 99) * 1000),
        },
        "drift_ms_first_to_last_100_packets": float(
            (np.median(arrivalLag[-100:]) - np.median(arrivalLag[:100])) * 1000
        ),
        "packets_arriving_>5ms_before_their_samples": early,
    }

    # 3. Labels from the observed segment starts (host clock)
    wall0 = session["taskStart"]["wall_ms"] / 1000
    tTask = t - wall0
    segs = [s for s in session["segments"] if s["observed_start_wall_ms"] is not None]
    starts = np.array([s["observed_start_wall_ms"] / 1000 for s in segs])
    lastSeg = segs[-1]
    # The task's end: the last segment's observed start + its duration, or the end of the log if stopped early
    with open(csvPath, newline="") as f:
        rows = list(csv.DictReader(f))
    tFrame = np.array([float(r["t_wall"]) / 1000 for r in rows])
    taskEnd = (
        lastSeg["observed_start_wall_ms"] / 1000 + lastSeg["duration_ms"] / 1000
        if session["status"] == "finished"
        else tFrame[-1]
    )
    segIdx = np.searchsorted(starts, t, side="right") - 1
    inTask = (segIdx >= 0) & (t < taskEnd)
    kind = np.zeros(nSamp, np.int8)
    trial = np.zeros(nSamp, np.int16)
    target = np.zeros(nSamp, np.int16)
    phase = np.zeros(nSamp, np.int16)
    segKind = np.array([KIND_CODES[s["kind"]] for s in segs], np.int8)
    for arr, key, dtype in ((trial, "trial", np.int16), (target, "target", np.int16), (phase, "phase", np.int16)):
        vals = np.array([s[key] for s in segs], dtype)
        arr[inTask] = vals[segIdx[inTask]]
    kind[inTask] = segKind[segIdx[inTask]]

    # 4. Cursor: displayed (held between frames) and planned (exact)
    def col(name):
        return np.array([float(r[name]) if r[name] != "" else np.nan for r in rows])

    cursorX = holdOnto(t, tFrame, col("cursor_x"))
    cursorY = holdOnto(t, tFrame, col("cursor_y"))
    cursorX[~inTask] = np.nan
    cursorY[~inTask] = np.nan

    config = session["config"]
    schedule = TrialSchedule(config["nTrials"], config["nTargets"], session["seed"], config.get("idleTrials", False))
    if schedule.targets != session["targetOrder"]:
        sys.exit("the seed does not rebuild the logged target order")
    sm = TaskStateMachine(config, schedule)
    plannedX = np.full(nSamp, np.nan)
    plannedY = np.full(nSamp, np.nan)
    targetX = np.full(nSamp, np.nan)
    targetY = np.full(nSamp, np.nan)
    # Planned path: the state machine's formula, vectorized per segment
    for seg in sm.segments:
        a, b = seg.start_ms / 1000, seg.end_ms / 1000
        m = inTask & (tTask >= a) & (tTask < b)
        if not m.any():
            continue
        if seg.kind != "trial" or seg.target == IDLE_TARGET:
            plannedX[m], plannedY[m] = 0.0, 0.0
            continue
        tx, ty = sm.targetPositions[seg.target]
        s = np.clip((tTask[m] - a) / (b - a), 0, 1)
        mj = 10 * s**3 - 15 * s**4 + 6 * s**5
        if seg.phase == 3:
            plannedX[m], plannedY[m] = tx * mj, ty * mj
        elif seg.phase in (4, CLENCH):
            plannedX[m], plannedY[m] = tx, ty
        elif seg.phase == 5:
            plannedX[m], plannedY[m] = tx * (1 - mj), ty * (1 - mj)
        else:
            plannedX[m], plannedY[m] = 0.0, 0.0
    # Target position follows the labels (observed phases)
    for tgt, (tx, ty) in sm.targetPositions.items():
        m = target == tgt
        targetX[m], targetY[m] = tx, ty
    # The observed end runs up to a frame past the planned end; the script is at the centre there
    tail = inTask & np.isnan(plannedX) & (tTask >= sm.duration_s)
    plannedX[tail], plannedY[tail] = 0.0, 0.0
    # Spot-check the vectorized path against the state machine itself
    rng = np.random.default_rng(0)
    pick = rng.choice(np.nonzero(inTask & ~np.isnan(plannedX))[0], size=2000, replace=False)
    err = max(
        max(abs(plannedX[i] - sm.stateAt(tTask[i]).planned_x), abs(plannedY[i] - sm.stateAt(tTask[i]).planned_y))
        for i in pick
    )
    checks["plannedPathSpotCheck_maxErr"] = float(err)

    # 5. Cross-check: labels vs the .bio trigger channel
    trigSample = np.repeat(trig, spp)
    expected = np.zeros(nSamp, np.int64)
    segTrig = np.array([s["trigger"] for s in segs])
    expected[inTask] = segTrig[segIdx[inTask]]
    # The trigger is attached to a whole packet when it arrives, so on the sample clock the
    # trigger channel changes up to about one packet (plus delivery) BEFORE the label does.
    # The k-th change in the channel is the k-th trigger the task set (check_trigger_alignment
    # verifies the sequences match).
    changePackets = np.nonzero(np.diff(trig) != 0)[0] + 1
    segChanges = [s for i, s in enumerate(segs) if i == 0 or s["trigger"] != segs[i - 1]["trigger"]][1:]
    pairs = [(p, s) for p, s in zip(changePackets, segChanges) if trig[p] == s["trigger"]]
    sampleLead = np.array([(t[p * spp] - s["observed_start_wall_ms"] / 1000) * 1000 for p, s in pairs])
    arrivalLag = np.array([(acq[p] - s["observed_start_wall_ms"] / 1000) * 1000 for p, s in pairs])
    agree = float(np.mean(trigSample[inTask] == expected[inTask]))
    checks["triggerChannelVsLabels"] = {
        "changes_matched": f"{len(pairs)} of {len(segChanges)}",
        "fraction_of_task_samples_agreeing": agree,
        "first_sample_of_trigger_packet_minus_label_ms": {
            "median": float(np.median(sampleLead)), "min": float(sampleLead.min()), "max": float(sampleLead.max()),
        },
        "packet_arrival_minus_label_ms": {
            "median": float(np.median(arrivalLag)), "min": float(arrivalLag.min()), "max": float(arrivalLag.max()),
        },
    }

    # 6. Write
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"{subject}_{stamp}")
    meta = {
        "subject": subject,
        "stamp": stamp,
        "files": {"session": os.path.basename(jsonPath), "log": os.path.basename(csvPath), "bio": os.path.basename(bioPath)},
        "fs_nominal": float(sigs["emg"]["fs"]),
        "fs_estimated": float(fsEst),
        "headset_to_host_offset_s": offset,
        "taskStart_wall_s": wall0,
        "taskEnd_wall_s": float(taskEnd),
        "status": session["status"],
        "kindCodes": {"outside": 0, **KIND_CODES},
        "gaps": [{"sample": int(g[0]), "missingSamples": int(g[1]), "missingBlocks": int(g[2])} for g in gaps],
        "counterNotes": counterNotes,
        "checks": checks,
    }
    np.savez(
        base + "_aligned.npz",
        emg=emg, t=t, t_task=tTask, kind=kind, trial=trial, target=target, phase=phase,
        trigger_bio=trigSample.astype(np.int32),
        cursor_x=cursorX, cursor_y=cursorY, planned_x=plannedX, planned_y=plannedY,
        target_x=targetX, target_y=targetY, gaps=gaps, meta=json.dumps(meta),
        segment_times=np.array(
            [[KIND_CODES[s["kind"]], s["trial"], s["target"], s["phase"], a, b]
             for s, a, b in zip(segs, starts, list(starts[1:]) + [taskEnd])]
        ),
    )
    with open(base + "_segments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment", "kind", "trial", "target", "phase", "trigger", "start_sample", "end_sample",
                    "start_t_task", "end_t_task", "planned_start_t_task"])
        ends = list(starts[1:]) + [taskEnd]
        for s, a, b in zip(segs, starts, ends):
            i0, i1 = np.searchsorted(t, a), np.searchsorted(t, b)
            w.writerow([s["index"], s["kind"], s["trial"], s["target"], s["phase"], s["trigger"], int(i0), int(i1),
                        f"{a - wall0:.6f}", f"{b - wall0:.6f}", f"{s['planned_start_wall_ms'] / 1000 - wall0:.6f}"])
    with open(base + "_alignment.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)

    # 7. Report
    print(f"{subject} {stamp}: {nSamp} EMG samples x {emg.shape[1]} ch, {nPackets} packets")
    hk = checks["headsetClock"]
    print(f"  sample rate: nominal {sigs['emg']['fs']:g} Hz, session mean {fsEst:.3f} Hz, "
          f"1 s local {hk['local_rate_1s_Hz']['min']:.2f}-{hk['local_rate_1s_Hz']['max']:.2f} Hz "
          f"(a constant rate would be off by up to {hk['constant_rate_fit_residual_max_abs_ms']:.1f} ms; "
          f"timestamp jitter {hk['jitter_around_1s_median_sd_ms']:.3f} ms)")
    print(f"  gaps: {len(gaps)}, {int(gaps[:, 1].sum()) if len(gaps) else 0} samples missing "
          f"({[int(g[1]) for g in gaps]})")
    if counterNotes:
        print(f"  counter vs timestamp disagreements (timestamp used): {counterNotes}")
    hc = checks["hostClock"]
    print(f"  headset->host offset {offset * 1000:.1f} ms (median arrival {hc['arrival_minus_headset_ms']['median']:.1f} ms), "
          f"drift over session {hc['drift_ms_first_to_last_100_packets']:.1f} ms")
    print(f"  task samples: {int(inTask.sum())} ({inTask.sum() / fsEst:.1f} s); trials labelled: {len(np.unique(trial[trial > 0]))}")
    tl = checks["triggerChannelVsLabels"]
    sl_, al_ = tl["first_sample_of_trigger_packet_minus_label_ms"], tl["packet_arrival_minus_label_ms"]
    print(f"  .bio trigger vs labels ({tl['changes_matched']} changes matched, "
          f"{tl['fraction_of_task_samples_agreeing'] * 100:.2f}% of task samples agree):")
    print(f"    trigger packet arrives {al_['median']:.1f} ms after the label (min {al_['min']:.1f}, max {al_['max']:.1f});")
    print(f"    its first sample was taken {sl_['median']:.1f} ms relative to the label "
          f"(min {sl_['min']:.1f}, max {sl_['max']:.1f})")
    print(f"  planned path spot check: max error {err:.2e}")
    print(f"  wrote {base}_aligned.npz, _segments.csv, _alignment.json")


if __name__ == "__main__":
    main()
