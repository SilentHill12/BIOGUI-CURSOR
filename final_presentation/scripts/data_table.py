"""
What data was collected (subject0): every session in sessions/subject0 (open loop, the cursor moves on
its own and the user follows it) and sessions/subject0_closed_loop (the decoder moves the cursor).

    python final_presentation/scripts/data_table.py

Duration of a session: first to last row of its cursor log (task time, START screen included).
Trials: trials completed (distinct trial numbers in the log; free-cursor sessions have none).

Writes results/data_sessions.csv (one row per session), results/data_summary.json (one row per kind)
and figures/data_table (the summary as a slide table).
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

KINDS = [  # (key, label, what the user does)
    ("training", "Training recordings", "Follow a moving dot with the tongue; clench on cue"),
    ("calibration", "Daily calibrations", "Same task, 16–32 trials at the start of a day"),
    ("center_out", "Live: center-out", "Steer the cursor to a target and back; clench to click"),
    ("pursuit", "Live: random targets", "Steer to targets anywhere on screen; clench to click"),
    ("free", "Live: laptop mouse", "Drive the real computer pointer and click"),
]


def session(folder: str) -> dict:
    s = json.load(open(glob.glob(f"{folder}/*_session_*.json")[0]))
    c = s["config"]
    log = glob.glob(f"{folder}/*cursor_log*.csv")[0]
    first = last = None
    trials = set()
    with open(log) as f:
        for r in csv.DictReader(f):
            t = float(r["t_perf"])
            first = t if first is None else first
            last = t
            if r["segment"] == "trial" and r["trial"] not in ("", "0"):
                trials.add(r["trial"])
    task = c["task"]
    closed = c.get("source") == "decoded"
    if not closed:
        kind = "training" if c["nTrials"] >= 64 else "calibration"
    else:
        kind = {"random_pursuit": "pursuit", "free_cursor": "free"}.get(task, "center_out")
    bio = sum(os.path.getsize(p) for p in glob.glob(f"{folder}/*.bio"))
    name = os.path.basename(folder)
    return {"session": name, "day": name[:10], "kind": kind, "task": task, "targets": c.get("nTargets"),
            "clench": "clench" in (c.get("phases_ms") or {}), "trials": len(trials) if task != "free_cursor" else 0,
            "minutes": round((last - first) / 60, 2), "status": s.get("status"), "emg_mb": round(bio / 1e6, 1),
            "decoder": os.path.basename(str((c.get("decoder") or {}).get("path", "")))}


def main() -> None:
    rows = [session(d) for base in ("subject0", "subject0_closed_loop")
            for d in sorted(glob.glob(str(S.REPO / "sessions" / base / "*"))) if os.path.isdir(d)]
    S.RES.mkdir(parents=True, exist_ok=True)
    with open(S.RES / "data_sessions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for key, label, what in KINDS:
        r = [x for x in rows if x["kind"] == key]
        summary.append({"kind": key, "label": label, "what": what, "sessions": len(r),
                        "days": len({x["day"] for x in r}), "trials": sum(x["trials"] for x in r),
                        "minutes": sum(x["minutes"] for x in r)})
    total = {"sessions": len(rows), "days": len({x["day"] for x in rows}), "trials": sum(x["trials"] for x in rows),
             "minutes": sum(x["minutes"] for x in rows), "emg_gb": sum(x["emg_mb"] for x in rows) / 1000,
             "first_day": min(x["day"] for x in rows), "last_day": max(x["day"] for x in rows)}
    (S.RES / "data_summary.json").write_text(json.dumps({"kinds": summary, "total": total}, indent=1))
    for x in summary:
        print(x)
    print(total)
    figure(summary, total)


def figure(summary, total) -> None:
    import matplotlib.pyplot as plt

    S.setup(16)
    cols = [("", 0.0, "left"), ("What the user does", 0.215, "left"), ("Sessions", 0.80, "right"),
            ("Trials", 0.895, "right"), ("Minutes", 0.97, "right")]
    n = len(summary)
    fig, ax = plt.subplots(figsize=(14.5, 0.62 * (n + 2) + 0.4))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(n + 1.6, -0.7)
    for name, x, ha in cols:
        ax.text(x, 0, name, ha=ha, va="center", fontsize=14, color=S.INK2, fontweight="bold")
    ax.plot([0, 0.97], [0.5, 0.5], color=S.INK2, lw=1.2)
    for i, r in enumerate(summary, start=1):
        live = r["kind"] in ("center_out", "pursuit", "free")
        ax.text(0, i, r["label"], va="center", fontsize=16, color=S.BLUE if live else S.INK, fontweight="bold")
        ax.text(0.215, i, r["what"], va="center", fontsize=14.5, color=S.INK)
        ax.text(0.80, i, f"{r['sessions']}", ha="right", va="center", fontsize=16)
        ax.text(0.895, i, f"{r['trials']}" if r["trials"] else "—", ha="right", va="center", fontsize=16)
        ax.text(0.97, i, f"{r['minutes']:.0f}", ha="right", va="center", fontsize=16)
        if i < n:
            ax.plot([0, 0.97], [i + 0.5, i + 0.5], color=S.GRID, lw=1)
    y = n + 1
    ax.plot([0, 0.97], [y - 0.5, y - 0.5], color=S.INK2, lw=1.2)
    ax.text(0, y, "Total", va="center", fontsize=16, fontweight="bold")
    ax.text(0.215, y, f"{total['days']} days, 16 EMG channels at ~2 kHz, {total['emg_gb']:.1f} GB", va="center",
            fontsize=14.5, color=S.INK2)
    for x, v in ((0.80, total["sessions"]), (0.895, total["trials"]), (0.97, round(total["minutes"]))):
        ax.text(x, y, f"{v}", ha="right", va="center", fontsize=16, fontweight="bold")
    S.save(fig, "data_table")


if __name__ == "__main__":
    main()
