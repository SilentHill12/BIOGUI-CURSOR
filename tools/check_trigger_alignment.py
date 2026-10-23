"""
Check that a recording's trigger channel matches its center-out session file.

    python tools/check_trigger_alignment.py Data/<...>_cursor_session_<stamp>.json [--bio FILE.bio]

BIOGUI stores one trigger value per data packet, together with the packet's arrival
time (acq_ts, Unix seconds). The session file stores when each trigger was set
(observed_start_wall_ms). This script:
- checks that the sequence of trigger values in the .bio equals the session's;
- for each trigger change, reports the delay from setTrigger to the first packet
  carrying the new value (expected: 0 to about one packet interval, ~100 ms);
- reports the packet interval and the EMG sample count.

Without --bio, the .bio is found as in keep_session.py.
"""

import argparse
import datetime
import json
import os
import statistics
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keep_session import STAMP_FORMAT, _SESSION_RE, findBio  # noqa: E402


def readBio(path: str) -> dict:
    """Read a BIOGUI .bio file: signals, acq_ts (Unix s per packet), trigger (per packet or None)."""
    with open(path, "rb") as f:
        buf = f.read()
    off = 0

    def take(fmt):
        nonlocal off
        vals = struct.unpack_from(fmt, buf, off)
        off += struct.calcsize(fmt)
        return vals

    (nSig,) = take("<I")
    fsBase, nSampBase = take("<fI")
    sigs = {}
    for _ in range(nSig):
        (nameLen,) = take("<I")
        (name,) = take(f"<{nameLen}s")
        fs, nSamp, nCh, dtype = take("<f2Ic")
        sigs[name.decode()] = {"fs": fs, "nSamp": nSamp, "nCh": nCh, "dtype": np.dtype("<" + dtype.decode())}
    (hasTrigger,) = take("<?")
    acq_ts = np.frombuffer(buf, "<f8", nSampBase, off)
    off += 8 * nSampBase
    for sig in sigs.values():
        n = sig["nSamp"] * sig["nCh"]
        sig["data"] = np.frombuffer(buf, sig["dtype"], n, off).reshape(sig["nSamp"], sig["nCh"])
        off += n * sig["dtype"].itemsize
    trigger = np.frombuffer(buf, "<i4", nSampBase, off) if hasTrigger else None
    return {"fsBase": fsBase, "acq_ts": acq_ts, "signals": sigs, "trigger": trigger}


def dedupe(values):
    out = []
    for v in values:
        if not out or out[-1] != v:
            out.append(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session")
    parser.add_argument("--bio")
    args = parser.parse_args()

    with open(args.session, encoding="utf-8") as f:
        session = json.load(f)
    bioPath = args.bio
    if bioPath is None:
        m = _SESSION_RE.match(os.path.basename(args.session))
        start = datetime.datetime.strptime(m.group("stamp"), STAMP_FORMAT)
        base = next(iter(session["recordings"].values()))
        bioPath = findBio(base, start)
        if bioPath is None:
            sys.exit("no matching .bio found; pass --bio")
    bio = readBio(bioPath)
    print(f"session: {args.session}\n  status {session['status']} ({session['endReason']}), "
          f"{session['config']['nTrials']} trials")
    print(f"bio:     {bioPath}")

    ts, trig = bio["acq_ts"], bio["trigger"]
    for name, sig in bio["signals"].items():
        print(f"  {name}: {sig['nSamp']} samples x {sig['nCh']} ch at {sig['fs']:g} Hz")
    if trig is None:
        sys.exit("FAIL: the recording has no trigger channel")
    dts = np.diff(ts) * 1000
    print(f"  packets: {len(ts)}, interval median {np.median(dts):.1f} ms, "
          f"p99 {np.percentile(dts, 99):.1f} ms, max {dts.max():.1f} ms")

    # Trigger changes in the recording: first packet carrying each new value
    changes = [i for i in range(len(trig)) if i == 0 or trig[i] != trig[i - 1]]
    bioSeq = [int(trig[i]) for i in changes]

    # Trigger changes in the session, in the order they were set
    segs = [s for s in session["segments"] if s["observed_start_wall_ms"] is not None]
    sessSeq = dedupe([s["trigger"] for s in segs])
    print(f"  trigger values: recording {len(bioSeq)} changes, session {len(sessSeq)} segments reached")

    # The recording starts at 0 (set before streaming) and may end at 0 after the task.
    if bioSeq[: len(sessSeq)] != sessSeq:
        k = next(i for i, (a, b) in enumerate(zip(bioSeq, sessSeq)) if a != b) if any(
            a != b for a, b in zip(bioSeq, sessSeq)) else min(len(bioSeq), len(sessSeq))
        print(f"FAIL: sequences differ at change {k}: recording {bioSeq[k:k + 5]} vs session {sessSeq[k:k + 5]}")
        sys.exit(1)
    extra = bioSeq[len(sessSeq):]
    print(f"  OK: the recording's trigger sequence matches the session"
          + (f" (then {extra} after the task)" if extra else ""))

    # Delay from setTrigger (session) to the first packet with the new value (recording).
    # Skip the first value (0): it was set before streaming started.
    delays = []
    for seg, i in zip(dedupeSegments(segs)[1:], changes[1: len(sessSeq)]):
        delays.append(ts[i] * 1000 - seg["observed_start_wall_ms"])
    delays.sort()
    print(f"  setTrigger -> first packet with the new value ({len(delays)} changes): "
          f"median {statistics.median(delays):.1f} ms, p99 {delays[int(0.99 * (len(delays) - 1))]:.1f} ms, "
          f"min {delays[0]:.1f} ms, max {delays[-1]:.1f} ms")
    late = [d for d in delays if d < -5 or d > 250]
    print("  OK: all within -5..250 ms" if not late else f"  WARN: {len(late)} outside -5..250 ms: {late[:10]}")


def dedupeSegments(segs):
    out = []
    for s in segs:
        if not out or out[-1]["trigger"] != s["trigger"]:
            out.append(s)
    return out


if __name__ == "__main__":
    main()
