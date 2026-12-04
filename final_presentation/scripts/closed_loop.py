"""
Closed-loop results for subject0, straight from the kept session files (no models needed).

    python final_presentation/scripts/closed_loop.py

Writes
- results/closed_loop_runs.csv, results/closed_loop_summary.json
- figures/closed_loop_timeline   every 8-target center-out run, targets hit and reach time
- figures/closed_loop_paths      cursor paths: best center-out run, and a random-target pursuit run
- figures/clicks_closed_loop     click latency from the cue, and a live clench-probability trace

Definitions
- target hit: the cursor reached the target and held it for the hold time within the 8 s timeout
  (the session's target_hit; returns are scored separately)
- reach time: go cue to first entry within holdTolerance of the target
- Fitts throughput (ISO 9241-9 style, as tools/score_pursuit.py): log2(D / W + 1) / reach time,
  D the distance to the target centre, W the tolerance diameter (2 x 0.12); per reached target,
  median per run
- clicks (center-out): tools/summarize_clicks.py, a hit is the first click from a CLENCH cue to
  500 ms after it; a false click is any other click, per minute of task time
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))
sys.path.insert(0, str(S.REPO / "tools"))
from summarize_clicks import summarize  # noqa: E402

CL = S.REPO / "sessions" / "subject0_closed_loop"
BEST_CENTER_OUT = "2026-11-19_16-30-25"  # 32/32 hit, 32/32 returned, 32/32 clicked
PURSUIT = "2026-11-18_19-32-14"  # random pursuit, 8 s timeout, standard window

# what changed before a run (from the session notes); shown on the timeline
EVENTS = {
    "2026-11-18_19-03-36": "neckband\nreseated",
    "2026-11-18_19-16-11": "switched\nmodel",
    "2026-11-19_16-20-49": "fixed\nloudness level",
    "2026-11-20_17-34-52": "recalibrated\n(fatigue)",
}


def sessionJson(folder: Path) -> dict:
    return json.loads(sorted(folder.glob("*_session_*.json"))[0].read_text(encoding="utf-8"))


def family(decoderFile: str) -> str:
    name = Path(decoderFile.replace("\\", "/")).name
    if name.startswith("gru"):
        return "GRU"
    if "_lkf" in name:
        return "CNN + Kalman"
    return "CNN"


def frameLog(folder: Path) -> dict:
    rows = list(csv.DictReader(open(sorted(folder.glob("*_cursor_log_*.csv"))[0], encoding="utf-8")))
    num = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])  # noqa: E731
    return {"t": num("t_perf"), "trial": num("trial").astype(int), "phase": num("phase").astype(int),
            "x": num("cursor_x"), "y": num("cursor_y"), "segment": np.array([r["segment"] for r in rows])}


def runs() -> list[dict]:
    out = []
    for folder in sorted(CL.iterdir()):
        s = sessionJson(folder)
        c = s["config"]
        if c["task"] != "center_out_8":
            continue
        tol = c["holdTolerance"]
        D = c["radius"]
        tr = s["trials"]
        reach = np.array([t["reach_ms"] / 1000 for t in tr if t.get("reach_ms")])
        tp = math.log2(D / (2 * tol) + 1) / reach if len(reach) else np.array([])
        clk = summarize(s)
        out.append({
            "run": folder.name, "day": folder.name[5:10], "time": folder.name[11:16].replace("-", ":"),
            "decoder": Path(s["decoder"]["file"].replace("\\", "/")).name, "family": family(s["decoder"]["file"]),
            "gain": c["decoder"]["gain"], "status": s["status"], "trials": len(tr),
            "hits": int(sum(t["target_hit"] for t in tr)), "returned": int(sum(t["returned"] for t in tr)),
            "reach_s_median": float(np.median(reach)), "reach_s_q25": float(np.percentile(reach, 25)),
            "reach_s_q75": float(np.percentile(reach, 75)), "fitts_bps_median": float(np.median(tp)),
            "clench_prompts": clk["clench_phases"], "clicked": clk["hits"], "false_clicks": clk["false"],
            "false_per_min": clk["false_per_min"], "task_min": clk["task_minutes"],
            "click_latency_ms_median": clk["latency_ms_median"],
        })
    return out


def clickLatencies() -> list[float]:
    """Every center-out CLENCH cue -> first click latency (s), all 8-target runs."""
    lat = []
    for folder in sorted(CL.iterdir()):
        s = sessionJson(folder)
        if s["config"]["task"] != "center_out_8" or "clicks" not in s:
            continue
        clicks = sorted(c["t_task_s"] for c in s["clicks"])
        t0 = s["taskStart"]["perf"]
        used = set()
        for g in s["segments"]:
            if g["kind"] == "trial" and g["phase"] == 7:
                a = g["planned_start_perf"] - t0
                b = a + g["duration_ms"] / 1000 + 0.5
                k = next((i for i, x in enumerate(clicks) if i not in used and a <= x <= b), None)
                if k is not None:
                    used.add(k)
                    lat.append(clicks[k] - a)
    return lat


def pursuitScore(folder: Path) -> dict:
    from score_pursuit import readFrames, scoreTrial

    s = sessionJson(folder)
    frames = readFrames(sorted(folder.glob("*_cursor_log_*.csv"))[0])
    tol = s["config"]["holdTolerance"]
    trials = [scoreTrial(r, frames, tol) for r in s["trials"]]
    tp = [t["throughput_bps"] for t in trials if t.get("throughput_bps")]
    return {"run": folder.name, "targets": len(trials), "hits": sum(t["outcome"] == "hit" for t in trials),
            "fitts_bps_median": float(np.median(tp)), "reach_s_median": float(np.median(
                [t["reach_ms"] / 1000 for t in trials if t["reach_ms"]])),
            "click_ms_median": float(np.median([t["click_ms"] for t in trials if t["click_ms"]]))}


# ---------------------------------------------------------------- figures

FAMILY_COLOR = {"CNN": S.BLUE, "CNN + Kalman": S.AQUA, "GRU": S.ORANGE}


def timeline(rs: list[dict]) -> None:
    import matplotlib.pyplot as plt

    S.setup(15)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True, gridspec_kw={"hspace": 0.18,
                                                                                    "height_ratios": [1.15, 1]})
    x = np.arange(len(rs))
    days = [r["day"] for r in rs]
    # day bands
    for i, d in enumerate(sorted(set(days))):
        idx = [k for k, dd in enumerate(days) if dd == d]
        for ax in (a1, a2):
            if i % 2 == 0:
                ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color="#f6f5f2", lw=0, zorder=0)
        a1.text((idx[0] + idx[-1]) / 2, 112, {"11-17": "Nov 17", "11-18": "Nov 18", "11-19": "Nov 19",
                                              "11-20": "Nov 20"}[d], ha="center", va="bottom", fontsize=15,
                color=S.INK, fontweight="bold")
    for k, r in enumerate(rs):
        col = FAMILY_COLOR[r["family"]]
        full = r["status"] == "finished"
        pct = 100 * r["hits"] / r["trials"]
        a1.plot(k, pct, "o", ms=13, color=col if full else "white", mec=col, mew=2.2, zorder=4)
        a1.text(k, pct - 7.5, f"{r['hits']}/{r['trials']}", ha="center", va="top", fontsize=11.5, color=S.INK2)
        a2.plot([k, k], [r["reach_s_q25"], r["reach_s_q75"]], color=col, lw=3, alpha=0.35, solid_capstyle="round",
                zorder=3)
        a2.plot(k, r["reach_s_median"], "o", ms=11, color=col if full else "white", mec=col, mew=2.2, zorder=4)
        if r["run"] in EVENTS:
            yev = 42 if list(EVENTS).index(r["run"]) % 2 == 0 else 28
            a1.text(k - 0.5, yev, EVENTS[r["run"]], ha="center", va="center", fontsize=11, color=S.INK2,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none"}, zorder=5)
            for ax in (a1, a2):
                ax.axvline(k - 0.5, color=S.MUTED, lw=1.1, ls=(0, (3, 3)), zorder=1)
    a1.set_ylim(20, 110)
    a1.set_yticks([25, 50, 75, 100])
    a1.set_ylabel("Targets hit (%)")
    S.ygrid(a1)
    a2.set_ylim(0, 6.2)
    a2.set_ylabel("Reach time (s)\nmedian, IQR")
    S.ygrid(a2)
    a2.set_xticks(x, [r["time"] for r in rs], rotation=0, fontsize=11.5)
    a2.set_xlim(-0.6, len(rs) - 0.4)
    from matplotlib.lines import Line2D

    h = [Line2D([], [], marker="o", ls="", ms=11, color=c, label=f) for f, c in FAMILY_COLOR.items()]
    h.append(Line2D([], [], marker="o", ls="", ms=11, color="white", mec=S.MUTED, mew=2, label="stopped early"))
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=13)
    S.save(fig, "closed_loop_timeline")


def paths() -> None:
    import matplotlib.pyplot as plt

    S.setup(15)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.4), gridspec_kw={"wspace": 0.08})
    # center-out
    folder = CL / BEST_CENTER_OUT
    s = sessionJson(folder)
    f = frameLog(folder)
    ax = axes[0]
    for t in s["trials"]:
        m = (f["trial"] == t["trial"]) & (f["phase"] == 3) & (f["segment"] == "trial")
        if m.sum() > 1:
            ax.plot(f["x"][m], f["y"][m], color=S.BLUE if t["target_hit"] else S.MISS, lw=1.6, alpha=0.8, zorder=3)
    for k, (tx, ty) in s["targetPositions"].items() if isinstance(s.get("targetPositions"), dict) else []:
        pass
    for k in range(8):
        a = 2 * math.pi * k / 8
        ax.add_patch(plt.Circle((0.7 * math.cos(a), 0.7 * math.sin(a)), s["config"]["holdTolerance"], fill=False,
                                color=S.INK, lw=1.6, zorder=4))
    ax.add_patch(plt.Circle((0, 0), s["config"]["holdTolerance"], fill=False, color=S.MUTED, lw=1.2, zorder=4))
    tr = s["trials"]
    ax.set_title(f"8-target center-out: {sum(t['target_hit'] for t in tr)}/{len(tr)} hit, "
                 f"{sum(t['returned'] for t in tr)}/{len(tr)} returned", fontsize=15)
    # pursuit
    folder = CL / PURSUIT
    s = sessionJson(folder)
    f = frameLog(folder)
    ax2 = axes[1]
    for t in s["trials"]:
        m = (f["trial"] == t["trial"]) & (f["phase"] == 3) & (f["segment"] == "trial")
        hit = t["outcome"] == "hit"
        if m.sum() > 1:
            ax2.plot(np.r_[t["start_x"], f["x"][m]], np.r_[t["start_y"], f["y"][m]],
                     color=S.BLUE if hit else S.MISS, lw=1.6, alpha=0.8, zorder=3)
        ax2.add_patch(plt.Circle((t["target_x"], t["target_y"]), s["config"]["holdTolerance"], fill=False,
                                 color=S.INK2 if hit else S.MISS, lw=0.9, zorder=2))
    ps = pursuitScore(folder)
    ax2.set_title(f"Random targets + clench to select: {ps['hits']}/{ps['targets']}", fontsize=15)
    for a in (ax, ax2):
        a.set_xlim(-1, 1)
        a.set_ylim(-1, 1)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color(S.GRID)
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], color=S.BLUE, lw=2.5, label="target reached"),
                        Line2D([], [], color=S.MISS, lw=2.5, label="timed out (8 s)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=14)
    S.save(fig, "closed_loop_paths")


def clicksFigure(lat: list[float], rs: list[dict]) -> None:
    import matplotlib.pyplot as plt

    S.setup(15)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.25})
    lat_ms = np.array(lat) * 1000
    a1.hist(lat_ms, bins=np.arange(200, 1300, 50), color=S.BLUE, edgecolor="white", lw=1.5, zorder=2)
    a1.axvline(np.median(lat_ms), color=S.INK, lw=1.4, ls=(0, (4, 3)))
    a1.text(np.median(lat_ms) + 25, a1.get_ylim()[1] * 0.92, f"median {np.median(lat_ms):.0f} ms", fontsize=13,
            color=S.INK)
    a1.set_xlabel("CLENCH cue → click (ms)\nincludes reaction time")
    a1.set_ylabel("Clicks")
    S.ygrid(a1)
    # live clench probability over ~25 s of the best run
    folder = CL / BEST_CENTER_OUT
    s = sessionJson(folder)
    t0 = s["taskStart"]["perf"]
    rows = list(csv.DictReader(open(sorted(folder.glob("*_cursor_decoder_*.csv"))[0], encoding="utf-8")))
    td = np.array([float(r["t_perf"]) for r in rows]) - t0
    pc = np.array([float(r["clench_p"]) for r in rows])
    w0 = s["segments"][1]["planned_start_perf"] - t0 + 0.0
    win = (td >= w0) & (td <= w0 + 26)
    for g in s["segments"]:
        a = g["planned_start_perf"] - t0
        b = a + g["duration_ms"] / 1000
        if b < w0 or a > w0 + 26 or g["kind"] != "trial":
            continue
        if g["phase"] == 7:
            a2.axvspan(a - w0, b - w0, color="#cde2fb", lw=0, zorder=0)
        elif g["phase"] in (3, 5):
            a2.axvspan(a - w0, b - w0, color="#efeeea", lw=0, zorder=0)
    a2.plot(td[win] - w0, pc[win], color=S.BLUE, lw=1.8, zorder=3)
    a2.axhline(0.8, color=S.INK2, lw=1.1, ls=(0, (3, 3)))
    a2.text(0.3, 0.83, "threshold", fontsize=12, color=S.INK2)
    ck = [c["t_task_s"] - w0 for c in s["clicks"] if 0 <= c["t_task_s"] - w0 <= 26]
    a2.plot(ck, [1.1] * len(ck), "v", ms=11, color=S.BLUE, mec="white", zorder=4, clip_on=False)
    a2.set_ylim(0, 1.15)
    a2.set_yticks([0, 0.5, 1])
    a2.set_xlim(0, 26)
    a2.set_xlabel("Time (s)")
    a2.set_ylabel("Clench probability")
    from matplotlib.patches import Patch

    a2.legend(handles=[Patch(color="#cde2fb", label="CLENCH cue"), Patch(color="#efeeea", label="moving the cursor")],
              loc="upper right", bbox_to_anchor=(1.0, -0.2), ncol=2, fontsize=12)
    S.save(fig, "clicks_closed_loop")


def main() -> None:
    rs = runs()
    S.RES.mkdir(parents=True, exist_ok=True)
    with open(S.RES / "closed_loop_runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    lat = clickLatencies()
    ps = [pursuitScore(CL / d) for d in ("2026-11-18_19-32-14", "2026-11-18_19-39-44")]
    finished = [r for r in rs if r["status"] == "finished"]
    summary = {
        "center_out_8_runs": len(rs), "finished_runs": len(finished),
        "targets_hit_total": [sum(r["hits"] for r in rs), sum(r["trials"] for r in rs)],
        "runs_32_of_32": [r["run"] for r in rs if r["hits"] == r["trials"] == 32],
        "clench_prompts_clicked_total": [sum(r["clicked"] for r in rs), sum(r["clench_prompts"] for r in rs)],
        "false_clicks_total": sum(r["false_clicks"] for r in rs),
        "false_per_min_overall": sum(r["false_clicks"] for r in rs) / sum(r["task_min"] for r in rs),
        "task_minutes_total": sum(r["task_min"] for r in rs),
        "click_latency_from_cue_ms": {"median": float(np.median(lat) * 1000), "q25": float(np.percentile(lat, 25) * 1000),
                                      "q75": float(np.percentile(lat, 75) * 1000), "n": len(lat)},
        "fitts_bps_best_center_out_run": max(r["fitts_bps_median"] for r in finished),
        "fitts_bps_median_over_finished_runs": float(np.median([r["fitts_bps_median"] for r in finished])),
        "pursuit": ps,
    }
    (S.RES / "closed_loop_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for r in rs:
        print(f"{r['run']} {r['family']:13s} {r['hits']:2d}/{r['trials']:2d} reach {r['reach_s_median']:.2f}s "
              f"fitts {r['fitts_bps_median']:.2f} clicks {r['clicked']}/{r['clench_prompts']} false {r['false_clicks']}")
    timeline(rs)
    paths()
    clicksFigure(lat, rs)


if __name__ == "__main__":
    main()
