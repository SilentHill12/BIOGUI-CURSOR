"""
End-to-end latency budget of the live system, from the closed-loop logs (subject0).

    python final_presentation/scripts/latency.py

Components, per decoded window:
- radio + buffering: the headset's packets reach the PC in bursts about every 100 ms; measured as the
  age of each window when it is decoded (host clock minus the window's headset timestamp), relative to
  the freshest 1% (the clocks' fixed offset is unknown, so this is a lower bound on the transit time)
- feature window: an RMS window of W ms reports the average activity over its span, i.e. it lags the
  muscle by about W / 2
- decoder: the logged processing time per output (features + network), median
- display: the task redraws at 60 Hz (logged frame interval about 16 ms): on average half a frame
Two configurations that both ran 32/32 closed-loop runs on 2026-11-20: the deployed 200 ms / 50 ms
windows (15:58) and the fast decoder with 100 ms / 25 ms windows (16:22).

Writes results/latency_budget.json and figures/latency_budget.
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

RUNS = {"200 ms windows\n(deployed)": "2026-11-20_15-58-52", "100 ms windows\n(fast decoder)": "2026-11-20_16-22-01"}


def budget(run: str) -> dict:
    folder = S.REPO / "sessions" / "subject0_closed_loop" / run
    s = json.load(open(glob.glob(str(folder / "*_session_*.json"))[0]))
    r = list(csv.DictReader(open(glob.glob(str(folder / "*_decoder_*.csv"))[0])))
    tp = np.array([float(x["t_perf"]) for x in r])
    dev = np.array([float(x["device_ts_us"]) for x in r]) / 1e6
    age = tp - dev
    age = age - np.percentile(age, 1)
    acq = np.unique([float(x["packet_acq_ts"]) for x in r])
    w = s["decoder"]["features"]["win_s"]
    return {"run": run, "win_ms": 1000 * w, "step_ms": 1000 * s["decoder"]["features"]["step_s"],
            "packet_interval_ms": float(np.median(np.diff(acq)) * 1000),
            "radio_buffer_ms": float(np.median(age) * 1000), "window_ms": 500 * w,
            "decoder_ms": float(np.median([float(x["process_ms"]) for x in r])),
            "display_ms": float(s["frameIntervals"]["median_ms"] / 2),
            "hits": sum(t["target_hit"] for t in s["trials"]), "trials": len(s["trials"])}


def main() -> None:
    rows = {k: budget(v) for k, v in RUNS.items()}
    for v in rows.values():
        v["total_ms"] = v["radio_buffer_ms"] + v["window_ms"] + v["decoder_ms"] + v["display_ms"]
    S.RES.mkdir(parents=True, exist_ok=True)
    (S.RES / "latency_budget.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(json.dumps(rows, indent=1))

    import matplotlib.pyplot as plt

    S.setup(16)
    fig, ax = plt.subplots(figsize=(12, 3.9))
    dec = np.mean([v["decoder_ms"] for v in rows.values()])
    parts = [("radio_buffer_ms", "radio + buffering", "#a8a7a1"), ("window_ms", "feature window", S.BLUE),
             ("decoder_ms", f"decoder ({dec:.1f} ms)", S.ORANGE), ("display_ms", "60 Hz display", S.AQUA)]
    names = list(rows)
    for i, n in enumerate(names):
        left = 0
        for key, lab, col in parts:
            w = rows[n][key]
            ax.barh(i, w, left=left, color=col, height=0.55, edgecolor="white", lw=2)
            if w > 12:
                ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=14,
                        color="white" if col == S.BLUE else S.INK)
            left += w
        ax.text(left + 4, i, f"≈ {left:.0f} ms   ({rows[n]['hits']}/{rows[n]['trials']} targets live)",
                va="center", fontsize=15, color=S.INK, fontweight="bold")
    ax.set_yticks(range(len(names)), names, fontsize=15)
    ax.invert_yaxis()
    ax.set_xlim(0, 270)
    ax.set_xlabel("Muscle activity → cursor on screen (ms)")
    ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=c, label=l) for _, l, c in parts], loc="upper center", ncol=4,
              bbox_to_anchor=(0.45, -0.32), fontsize=14)
    S.save(fig, "latency_budget")


if __name__ == "__main__":
    main()
