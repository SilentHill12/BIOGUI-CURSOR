"""
Score a random pursuit session (biogui/modules/center_out/pursuit.py).

    python tools/score_pursuit.py <cursor_session_<stamp>.json, or its kept folder> [--json out.json]

Per target, from the session file's trials and the frame log:
- outcome: hit (held, then clicked), no_click (held, no click in time), timeout_reach
- reach time: target appearance to first entry within holdTolerance
- path efficiency: straight distance from the start to the tolerance circle over the path
  the cursor actually took until that first entry (1 = straight)
- throughput (Fitts): log2(D / W + 1) / reach time, D the distance to the target centre and
  W the tolerance diameter
- click time: CLENCH cue to click
Totals: hit rate, target hit rate, medians, and false clicks (clicks outside the CLENCH cue)
per minute of task.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from biogui.modules.center_out.state_machine import CLENCH, MOVE_OUT  # noqa: E402


def findSession(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob("cursor_session_*.json"))
        if not found:
            sys.exit(f"no cursor_session_*.json in {p}")
        return found[0]
    return p


def readFrames(csvPath: Path) -> dict:
    """Frame log columns as arrays (trial, phase, cursor and time)."""
    with open(csvPath, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    num = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])  # noqa: E731
    return {"t": num("t_perf"), "trial": num("trial").astype(int), "phase": num("phase").astype(int),
            "x": num("cursor_x"), "y": num("cursor_y"), "segment": np.array([r["segment"] for r in rows])}


def scoreTrial(r: dict, frames: dict, tol: float) -> dict:
    out = {k: r[k] for k in ("trial", "outcome", "distance", "reach_ms", "click_ms")}
    reached = r["reach_ms"] is not None
    if reached:
        D = r["distance"]
        out["throughput_bps"] = math.log2(D / (2 * tol) + 1) / (r["reach_ms"] / 1000)
        # the path until the first entry: move-out frames of this trial up to the first hold
        m = (frames["trial"] == r["trial"]) & (frames["segment"] == "trial")
        idx = np.nonzero(m)[0]
        if len(idx):
            first = idx[0]
            later = idx[frames["phase"][idx] != MOVE_OUT]
            last = later[0] if len(later) else idx[-1]
            x, y = frames["x"][first:last + 1], frames["y"][first:last + 1]
            x = np.concatenate([[r["start_x"]], x])
            y = np.concatenate([[r["start_y"]], y])
            path = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
            straight = max(D - tol, 0.0)
            out["path_efficiency"] = straight / path if path > 0 else float("nan")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--json", help="write the scores here")
    args = p.parse_args()

    sessionPath = findSession(args.session)
    s = json.loads(sessionPath.read_text(encoding="utf-8"))
    cfg = s["config"]
    if cfg.get("task") != "random_pursuit":
        sys.exit(f"{sessionPath.name} is a {cfg.get('task')} session, not random_pursuit")
    frames = readFrames(sessionPath.parent / s["frameLog"])
    tol = cfg["holdTolerance"]
    trials = [scoreTrial(r, frames, tol) for r in s["trials"]]

    n = len(trials)
    hits = sum(t["outcome"] == "hit" for t in trials)
    reached = [t for t in trials if t["reach_ms"] is not None]
    med = lambda k, ts: float(np.nanmedian([t[k] for t in ts if t.get(k) is not None])) if ts else float("nan")  # noqa: E731
    clicks = s.get("clicks", [])
    false = [c for c in clicks if c.get("phase") != CLENCH]
    taskMin = (s["segments"][-1]["planned_start_wall_ms"] - s["segments"][0]["planned_start_wall_ms"]
               - cfg["start_ms"]) / 60000 if s["segments"] else float("nan")
    summary = {
        "session": sessionPath.name, "targets": n, "hits": hits, "targets_reached": len(reached),
        "no_click": sum(t["outcome"] == "no_click" for t in trials),
        "timeouts": sum(t["outcome"] == "timeout_reach" for t in trials),
        "median_reach_ms": med("reach_ms", reached), "median_click_ms": med("click_ms", [t for t in trials if t["click_ms"]]),
        "median_path_efficiency": med("path_efficiency", reached), "median_throughput_bps": med("throughput_bps", reached),
        "false_clicks": len(false), "false_clicks_per_min": len(false) / taskMin if taskMin > 0 else float("nan"),
        "task_min": taskMin,
    }

    print(f"{sessionPath.name}: {n} targets, {s.get('endReason')}")
    print(f"  {'trial':>5s} {'outcome':>13s} {'dist':>5s} {'reach':>7s} {'path eff':>8s} {'bits/s':>6s} {'click':>6s}")
    for t in trials:
        f = lambda k, fmt: format(t[k], fmt) if t.get(k) is not None else "-"  # noqa: E731
        print(f"  {t['trial']:5d} {t['outcome']:>13s} {t['distance']:5.2f} {f('reach_ms', '7.0f'):>7s} "
              f"{f('path_efficiency', '8.2f'):>8s} {f('throughput_bps', '6.2f'):>6s} {f('click_ms', '6.0f'):>6s}")
    print(f"hits {hits}/{n} (reached {len(reached)}, held but no click {summary['no_click']}, "
          f"timed out {summary['timeouts']})")
    print(f"median reach {summary['median_reach_ms']:.0f} ms, path efficiency {summary['median_path_efficiency']:.2f}, "
          f"throughput {summary['median_throughput_bps']:.2f} bits/s, click {summary['median_click_ms']:.0f} ms after the cue")
    print(f"false clicks (outside the CLENCH cue): {len(false)}, {summary['false_clicks_per_min']:.2f}/min "
          f"over {taskMin:.1f} min")
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "trials": trials}, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
