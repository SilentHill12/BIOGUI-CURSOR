"""
Summarize the jaw-clench clicks of a closed-loop session run with a clench decoder.

    python tools/summarize_clicks.py <...>_cursor_session_<stamp>.json
    python tools/summarize_clicks.py sessions/<subject>/<stamp>

align_session.py does not support closed-loop sessions, so this reads the session file
directly: its "clicks" (time of each click since the task started) and its "segments"
(when each CLENCH phase was actually shown).

- hit: the first click from the start of a CLENCH phase to 500 ms after its end;
  latency is from the CLENCH cue (it includes the subject's reaction, ~200 ms on subject2);
- missed: a CLENCH phase with no click;
- false: every other click, per minute of task time (START screen excluded), and where
  it happened (trial phase, rest).

Only CLENCH phases that were shown count, so trials that timed out before the target was
held have none.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AFTER_S = 0.5
PHASES = {1: "hold center", 2: "cue", 3: "move out", 4: "hold target", 5: "move back", 6: "hold end", 7: "clench"}


def sessionFile(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob("*_cursor_session_*.json"))
        if not found:
            sys.exit(f"no *_cursor_session_*.json in {p}")
        return found[-1]
    return p


def summarize(session: dict) -> dict:
    if "clicks" not in session:
        sys.exit("this session has no clicks: it was not run with a clench decoder")
    events = sorted(session["clicks"], key=lambda c: c["t_task_s"])
    clicks = [c["t_task_s"] for c in events]
    segs = session["segments"]
    clench = [(s["planned_start_perf"] - session["taskStart"]["perf"], s["duration_ms"] / 1000, s["trial"])
              for s in segs if s["kind"] == "trial" and s["phase"] == 7]
    used = [False] * len(clicks)
    lat = []
    for start, dur, _ in clench:
        k = next((i for i, t in enumerate(clicks) if not used[i] and start <= t <= start + dur + AFTER_S), None)
        if k is not None:
            used[k] = True
            lat.append(clicks[k] - start)
    false = [c for c, u in zip(events, used) if not u]
    where = {}
    for c in false:
        name = PHASES.get(c["phase"], "?") if c["segment"] == "trial" else c["segment"]
        where[name] = where.get(name, 0) + 1
    start = next((s for s in segs if s["kind"] == "start"), None)
    t0 = start["duration_ms"] / 1000 if start else 0.0
    end = segs[-1]["planned_start_perf"] - session["taskStart"]["perf"] + segs[-1]["duration_ms"] / 1000
    minutes = max(end - t0, 1e-9) / 60
    return {"clench_phases": len(clench), "hits": len(lat), "missed": len(clench) - len(lat),
            "latency_ms_median": float(np.median(lat) * 1000) if lat else None,
            "latency_ms_p90": float(np.percentile(lat, 90) * 1000) if lat else None,
            "clicks": len(clicks), "false": len(false), "false_per_min": len(false) / minutes,
            "false_where": where, "task_minutes": minutes, "settings": session.get("click")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="cursor_session_<stamp>.json or its kept folder")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = p.parse_args()
    path = sessionFile(args.session)
    s = summarize(json.loads(path.read_text(encoding="utf-8")))
    if args.json:
        print(json.dumps(s, indent=1))
        return
    print(f"{path.name}: click settings {s['settings']}")
    print(f"  CLENCH phases shown {s['clench_phases']}: clicked {s['hits']}, missed {s['missed']}")
    if s["hits"]:
        print(f"  latency from the CLENCH cue: median {s['latency_ms_median']:.0f} ms, 90th percentile "
              f"{s['latency_ms_p90']:.0f} ms")
    print(f"  clicks {s['clicks']}; false {s['false']} = {s['false_per_min']:.2f} per minute over "
          f"{s['task_minutes']:.1f} min; where: {s['false_where'] or 'none'}")


if __name__ == "__main__":
    main()
