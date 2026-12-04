"""
Usage numbers of the laptop-mouse sessions (subject0, 2026-11-20 17:44-17:56): the decoder drove the
Windows pointer, a jaw clench left-clicked where it was (clicks on BIOGUI's own windows blocked).

    python final_presentation/scripts/laptop_mouse.py

From each session file's systemMouseEvents: time under tongue control (engage to disengage),
clicks sent, clicks blocked. Writes results/laptop_mouse.json.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402


def main() -> None:
    out = []
    for d in sorted(glob.glob(str(S.REPO / "sessions" / "subject0_closed_loop" / "2026-11-20_17-*"))):
        s = json.load(open(glob.glob(d + "/*_session_*.json")[0]))
        if s["config"]["task"] != "free_cursor":
            continue
        ev = s.get("systemMouseEvents", [])
        t, control = None, 0.0
        for e in ev:
            if e["event"] == "engage" and t is None:
                t = e["t_task_s"]
            elif e["event"] in ("disengage", "release") and t is not None:
                control += e["t_task_s"] - t
                t = None
        clicks = [e for e in ev if e["event"] == "click"]
        out.append({"run": Path(d).name, "clicks_enabled": s["config"]["systemMouse"]["clicks"],
                    "gain": s["config"]["decoder"]["gain"], "minutes_under_control": round(control / 60, 2),
                    "clicks_sent": sum(not c.get("blocked") for c in clicks),
                    "clicks_blocked": sum(bool(c.get("blocked")) for c in clicks)})
    tot = {"minutes_under_control": round(sum(o["minutes_under_control"] for o in out), 1),
           "clicks_sent": sum(o["clicks_sent"] for o in out if o["clicks_enabled"])}
    S.RES.mkdir(parents=True, exist_ok=True)
    (S.RES / "laptop_mouse.json").write_text(json.dumps({"sessions": out, "total": tot}, indent=1), encoding="utf-8")
    print(json.dumps({"sessions": out, "total": tot}, indent=1))


if __name__ == "__main__":
    main()
