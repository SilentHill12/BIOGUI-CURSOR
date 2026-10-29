"""
tools/align_session.py on a synthetic recording with known truth: a GAPWatch-like
headset whose sample rate wanders, which drops blocks, whose clock is offset from
the host's, and whose packets arrive with jitter.
"""

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from biogui.modules.center_out.runner import TaskRunner
from biogui.modules.center_out.schedule import TrialSchedule
from biogui.modules.center_out.session_log import SessionLogger, sidecarPaths
from biogui.modules.center_out.sources import ScriptedSource
from biogui.modules.center_out.state_machine import TaskStateMachine

REPO = Path(__file__).resolve().parents[1]
BLOCK = 5  # EMG samples per counter/timestamp block
PACKET_BLOCKS = 40  # blocks per packet (200 EMG samples)
LATENCY_MIN = 0.010  # fastest delivery, s


def writeBio(path, emg, counter, devTs_us, acq, trig):
    sigs = [
        ("emg", 2000.0, emg.shape[0], emg.shape[1], "i", emg.astype("<i4")),
        ("battery", 400.0, len(counter), 1, "i", np.zeros((len(counter), 1), "<i4")),
        ("counter", 400.0, len(counter), 1, "B", counter.astype("u1").reshape(-1, 1)),
        ("ts", 400.0, len(counter), 1, "Q", devTs_us.astype("<u8").reshape(-1, 1)),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(sigs)))
        f.write(struct.pack("<fI", 2000.0 * len(acq) / emg.shape[0], len(acq)))
        for name, fs, n, nCh, dt, _ in sigs:
            f.write(struct.pack(f"<I{len(name)}sf2Ic", len(name), name.encode(), fs, n, nCh, dt.encode()))
        f.write(struct.pack("<?", True))
        f.write(np.asarray(acq, "<f8").tobytes())
        for *_, data in sigs:
            f.write(data.tobytes())
        f.write(np.asarray(trig, "<i4").tobytes())


def test_alignment_recovers_true_sample_times(testConfig, tmp_path):
    rng = np.random.default_rng(1)
    T0 = 1.8e9  # host Unix time when the headset starts

    # Host-time truth of every block the headset produced: rate wanders around 1994 Hz
    nBlocksAll = 15000  # 37.5 s of blocks, longer than the 20 s task
    period = BLOCK / (1994 + 2.5 * np.sin(np.linspace(0, 3, nBlocksAll)))
    blockTrue = T0 + np.concatenate([[0], np.cumsum(period[:-1])])
    dropped = np.zeros(nBlocksAll, bool)
    dropped[3000:3018] = True
    dropped[9000:9022] = True
    kept = np.nonzero(~dropped)[0]
    kept = kept[: len(kept) // PACKET_BLOCKS * PACKET_BLOCKS]
    nBlocks, nPackets = len(kept), len(kept) // PACKET_BLOCKS

    # Headset clock: 0.6 s ahead of the host, microseconds, small jitter
    devTs_us = np.rint((blockTrue[kept] + 0.6 + rng.normal(0, 50e-6, nBlocks)) * 1e6)
    counter = kept % 256
    sampleTrue = (blockTrue[kept][:, None] + np.arange(BLOCK)[None, :] * period[kept][:, None] / BLOCK).ravel()

    # Packets arrive after their last sample, with jittered delivery
    lastSample = sampleTrue[np.arange(1, nPackets + 1) * PACKET_BLOCKS * BLOCK - 1]
    acq = lastSample + LATENCY_MIN + rng.exponential(0.015, nPackets)

    # Run the task on the host clock, starting 2 s after the headset; record trigger changes
    clock = {"t": T0 + 2.0}
    sched = TrialSchedule(testConfig["nTrials"], testConfig["nTargets"], testConfig["seed"])
    sm = TaskStateMachine(testConfig, sched)
    subjDir = tmp_path / "S99" / "stamp"
    subjDir.mkdir(parents=True)
    csvPath, jsonPath = sidecarPaths(str(subjDir / "rec"), str(tmp_path), "2027-01-01_00-00-00")
    logger = SessionLogger(csvPath, jsonPath, testConfig, sched, sm, extra={"recordings": {}})
    sets = [(0.0, 0)]
    runner = TaskRunner(
        sm, ScriptedSource(sm), lambda v: sets.append((clock["t"], v)), logger,
        clock=lambda: clock["t"], wallClock=lambda: clock["t"],
    )
    runner.start()
    while not runner.done:
        runner.tick()
        clock["t"] += 1 / 60 + rng.uniform(-0.002, 0.004)
    runner.stop("completed")
    setTimes = np.array([s[0] for s in sets])
    trig = np.array([sets[np.searchsorted(setTimes, a, side="right") - 1][1] for a in acq])

    emg = np.zeros((nBlocks * BLOCK, 2), np.int32)
    writeBio(subjDir / "rec_2027-01-01_00-00-40.bio", emg, counter, devTs_us, acq, trig)

    out = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(REPO / "tools" / "align_session.py"), str(subjDir), "--out", str(out)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    d = np.load(out / "S99_stamp_aligned.npz")
    meta = json.loads(str(d["meta"]))

    # Gaps found exactly
    assert d["gaps"][:, 2].tolist() == [18, 22]
    # Sample times: late by a constant (the fastest delivery), plus < 0.5 ms error
    err = (d["t"] - sampleTrue) * 1000
    assert abs(np.median(err) - LATENCY_MIN * 1000) < 3
    assert np.percentile(np.abs(err - np.median(err)), 99) < 0.5
    # A constant-rate assumption would have been several times worse; the script reports that
    assert meta["checks"]["headsetClock"]["constant_rate_fit_residual_max_abs_ms"] > 2

    # Labels from the observed segment starts, evaluated at the true sample times
    session = json.loads(Path(jsonPath).read_text())
    segs = [s for s in session["segments"] if s["observed_start_wall_ms"] is not None]
    starts = np.array([s["observed_start_wall_ms"] / 1000 for s in segs])
    tShift = sampleTrue + LATENCY_MIN  # the script's clock carries that constant
    idx = np.searchsorted(starts, tShift, side="right") - 1
    inTask = (idx >= 0) & (tShift < starts[-1] + segs[-1]["duration_ms"] / 1000)
    truePhase = np.where(inTask, np.array([s["phase"] for s in segs])[idx], 0)
    mismatch = np.mean(truePhase != d["phase"])
    assert mismatch < 0.002  # only samples within ~1 ms of a boundary
    assert set(np.unique(d["trial"][d["trial"] > 0])) == set(range(1, testConfig["nTrials"] + 1))

    # Segmenting by trial, then phase, with a channel dropped
    sys.path.insert(0, str(REPO / "tools"))
    from segment_session import load_segmented

    res = subprocess.run(
        [sys.executable, str(REPO / "tools" / "segment_session.py"), str(out / "S99_stamp_aligned.npz"),
         "--drop-channels", "0"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    trials, info = load_segmented(str(out / "S99_stamp_segmented.npz"))
    assert info["channels"] == [1] and info["dropped_channels"] == [0]
    assert [t["trial"] for t in trials] == list(range(1, testConfig["nTrials"] + 1))
    assert [t["target"] for t in trials] == sched.targets
    for t in trials:
        assert sorted(t["phases"]) == [1, 2, 3, 4, 5, 6]
        for p in t["phases"].values():
            assert p["emg"].shape == (len(p["t"]), 1)
            assert np.all(d["phase"][p["start_sample"]:p["end_sample"]] == p["phase"])
    # Every missing sample that falls in a trial phase is counted once
    dropped = np.concatenate([np.arange(3000, 3018), np.arange(9000, 9022)])
    droppedTimes = (blockTrue[dropped][:, None] + np.arange(BLOCK)[None, :] * period[dropped][:, None] / BLOCK).ravel()
    tShiftDropped = droppedTimes + LATENCY_MIN
    ends = list(starts[1:]) + [starts[-1] + segs[-1]["duration_ms"] / 1000]
    inTrialPhase = sum(
        int(np.sum((tShiftDropped >= a) & (tShiftDropped < b)))
        for s, a, b in zip(segs, starts, ends) if s["kind"] == "trial"
    )
    counted = sum(p["gap_samples"] for t in trials for p in t["phases"].values())
    assert inTrialPhase > 0
    assert abs(counted - inTrialPhase) <= 2  # the script spaces missing samples evenly in each gap
