"""
Compare decoders across live closed-loop center-out runs, from the session files alone (no EMG needed).

    python analysis/live_compare.py --sessions <root>/sessions/subject0_closed_loop --day 2026-11-20 \
        --out analysis/figures/live_2026-11-20

For each run: targets hit and returns completed (session file), reach and return times, direction of the decoded
velocity against the direction from the cursor to its goal while the cursor is travelling (move-out and move-back
phases, cursor outside the goal, decoded velocity not zero, from the frame log), the on-screen cursor speed toward the
goal (mean frame-to-frame cursor displacement, so it includes the gain), path efficiency of the reaches that hit
(straight-line distance / path length; CSV only, about 0.99 for every decoder so it does not separate them), returns
completed, and clicks (a click during the CLENCH phase vs anywhere else).
Writes three figures (scorecard, timeline, trajectories) and a CSV of the per-run numbers.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
from pathlib import Path

import numpy as np

MOVE_OUT, MOVE_BACK, CLENCH = 3, 5, 7
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]  # validated default categorical order (slots 1, 2, 3, 5)


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: [r[k] for r in rows] for k in rows[0]}


def num(col):
    return np.array([float(v) if v not in ("", None) else np.nan for v in col])


def describe(decoderPath: str) -> tuple[str, str]:
    """(family, short label) from the decoder file name."""
    n = Path(decoderPath).name
    if n.startswith("gru"):
        return "GRU", "GRU"
    kf = "_lkf" in n
    refit = "_refit_" in n
    if "w100s25" in n:
        base = "Fast CNN (100 ms windows)"
    elif "_ll" in n:
        base = "Line-length CNN"
    else:
        base = "CNN"
    fam = base + (" + Kalman filter" if kf else "")
    return fam, fam + (" (ReFIT)" if refit else "")


def analyse(folder: Path) -> dict | None:
    sess = glob.glob(str(folder / "*_cursor_session_*.json"))
    log = glob.glob(str(folder / "*_cursor_log_*.csv"))
    if not sess or not log:
        return None
    d = json.load(open(sess[0]))
    cfg = d["config"]
    if cfg.get("task", "").startswith("free") or cfg.get("source") != "decoded":
        return None
    L = read_csv(log[0])
    t = num(L["t_perf"])
    ph, tr = num(L["phase"]), num(L["trial"])
    cx, cy, tx, ty = (num(L[k]) for k in ("cursor_x", "cursor_y", "target_x", "target_y"))
    vx, vy = num(L["decoded_vx"]), num(L["decoded_vy"])
    goal = np.full((len(t), 2), np.nan)
    goal[ph == MOVE_OUT] = np.column_stack([tx, ty])[ph == MOVE_OUT]
    goal[ph == MOVE_BACK] = 0.0
    toGoal = goal - np.column_stack([cx, cy])
    dist = np.hypot(*toGoal.T)
    tol = cfg.get("holdTolerance") or cfg["targetSize"]
    travelling = np.isin(ph, (MOVE_OUT, MOVE_BACK)) & (dist > tol)
    dec = np.column_stack([vx, vy])
    nz = travelling & (np.hypot(vx, vy) > 0)
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(dec[nz, 1], dec[nz, 0]) -
                                                  np.arctan2(toGoal[nz, 1], toGoal[nz, 0]))))))
    # on-screen cursor velocity toward the goal, frame to frame
    dtf = np.diff(t)
    vel = np.column_stack([np.diff(cx), np.diff(cy)]) / np.where(dtf > 0, dtf, np.nan)[:, None]
    u = toGoal[:-1] / np.where(dist[:-1] > 0, dist[:-1], np.nan)[:, None]
    toward = np.sum(vel * u, 1)
    tw = travelling[:-1] & (tr[:-1] == tr[1:]) & (ph[:-1] == ph[1:])
    # per trial
    trials = d["trials"]
    clicks = d.get("clicks") or []
    clenchTrials = {int(x) for x in np.unique(tr[ph == CLENCH]) if x > 0}
    clickedTrials = {c["trial"] for c in clicks if c.get("phase") == CLENCH}
    falseClicks = sum(1 for c in clicks if c.get("phase") != CLENCH)
    eff, paths, perTrial = [], [], []
    start = dt.datetime.strptime(folder.name, "%Y-%m-%d_%H-%M-%S")
    for tri in trials:
        k = tri["trial"]
        m = (tr == k) & (ph == MOVE_OUT)
        if m.sum() < 2:
            continue
        P = np.column_stack([cx[m], cy[m]])
        paths.append((P, tri["target"], tri.get("target_hit", False)))
        if tri.get("target_hit"):
            inside = np.nonzero(np.hypot(*(P - [tx[m][0], ty[m][0]]).T) <= tol)[0]
            end = inside[0] + 1 if len(inside) else len(P)
            seg = P[:end]
            length = np.sum(np.hypot(*np.diff(seg, axis=0).T))
            if length > 0:
                eff.append(min(np.hypot(*(seg[-1] - seg[0])) / length, 1.0))
        a_m = nz & (tr == k)
        a_k = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(dec[a_m, 1], dec[a_m, 0]) -
                                                      np.arctan2(toGoal[a_m, 1], toGoal[a_m, 0]))))))
        perTrial.append({"trial": k, "hit": bool(tri.get("target_hit")), "returned": bool(tri.get("returned")),
                         "reach_s": tri["reach_ms"] / 1000 if tri.get("reach_ms") else None,
                         "clock": start + dt.timedelta(seconds=(tri.get("end_ms") or 0) / 1000),
                         "in22": float(np.mean(a_k < 22.5)) if len(a_k) else np.nan})
    fam, label = describe(cfg["decoder"]["path"])
    n = len(trials)
    reach = [x["reach_s"] for x in perTrial if x["reach_s"]]
    ret = [tri["return_ms"] / 1000 for tri in trials if tri.get("return_ms")]
    return {
        "run": folder.name, "time": start.strftime("%H:%M"), "family": fam, "label": label,
        "decoder": Path(cfg["decoder"]["path"]).name, "gain": cfg["decoder"].get("gain"),
        "status": d.get("status"), "trials": n,
        "hit": float(np.mean([bool(x.get("target_hit")) for x in trials])) if n else np.nan,
        "returned": float(np.mean([bool(x.get("returned")) for x in trials])) if n else np.nan,
        "reach_s": float(np.median(reach)) if reach else np.nan,
        "return_s": float(np.median(ret)) if ret else np.nan,
        "in22": float(np.mean(ang < 22.5)), "in45": float(np.mean(ang < 45)),
        "toward": float(np.nanmean(toward[tw])), "efficiency": float(np.mean(eff)) if eff else np.nan,
        "clicks_in_clench": len(clickedTrials & clenchTrials) / max(len(clenchTrials), 1),
        "false_clicks": falseClicks, "paths": paths, "per_trial": perTrial,
        "targets": json.load(open(sess[0]))["targetPositions"], "tol": tol,
    }


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True, help="folder holding the closed-loop session folders")
    ap.add_argument("--day", required=True, help="YYYY-MM-DD")
    ap.add_argument("--out", required=True, help="prefix for the figures and CSV")
    ap.add_argument("--confounded", nargs="*", default=[], help="run stamps (HH-MM-SS) to mark as not a fair test")
    ap.add_argument("--events", nargs="*", default=[],
                    help="timeline annotations 'HH:MM[-HH:MM]=text' (a span is shaded, a time is a line)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    runs = [r for f in sorted(Path(args.sessions).glob(f"{args.day}_*")) if (r := analyse(f))]
    fams = list(dict.fromkeys(r["family"] for r in runs))
    color = {f: SERIES[i] for i, f in enumerate(fams)}
    conf = lambda r: r["run"].split("_")[1] in args.confounded  # noqa: E731
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    keys = ["run", "time", "label", "decoder", "gain", "status", "trials", "hit", "returned", "reach_s", "return_s",
            "in22", "in45", "toward", "efficiency", "clicks_in_clench", "false_clicks"]
    with open(f"{out}_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in runs:
            w.writerow([r[k] if not isinstance(r[k], float) else round(r[k], 4) for k in keys])

    # ---------------------------------------------------------------- 1. scorecard
    panels = [("hit", "Targets hit (%)", 100, "{:.0f}"), ("reach_s", "Median time to reach the target (s)", 1, "{:.1f}"),
              ("in22", "Decoded direction within 22.5° of the goal (%)", 100, "{:.0f}"),
              ("toward", "Cursor speed toward the goal\n(workspace units / s)", 1, "{:.2f}"),
              ("returned", "Returns to the center completed (%)", 100, "{:.0f}"),
              ("clicks_in_clench", "CLENCH cues answered with a click (%)", 100, "{:.0f}")]
    nl = "\n"
    labels = [r["time"] + nl + ("ReFIT" if "ReFIT" in r["label"] else "") + nl + f"{r['trials']} trials" for r in runs]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    x = np.arange(len(runs))
    for ax, (key, title, sc, fmt) in zip(axes.flat, panels):
        style(ax)
        vals = np.array([r[key] * sc for r in runs])
        bars = ax.bar(x, vals, width=0.72, color=[color[r["family"]] for r in runs], edgecolor=SURFACE, linewidth=2,
                      hatch=None)
        for b, r, v in zip(bars, runs, vals):
            if conf(r):
                b.set_hatch("//")
                b.set_alpha(0.45)
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
        ax.set_xticks(x, labels, fontsize=7.2, color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, np.nanmax(vals) * 1.18)
    handles = [Patch(color=color[f], label=f) for f in fams]
    if args.confounded:
        handles.append(Patch(facecolor="#bbbbbb", hatch="//", alpha=0.45,
                             label="not a fair test (EMG pattern had changed since the calibration)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"Live closed-loop center-out runs, {args.day}: one bar per run, in time order", fontsize=13,
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(f"{out}_scorecard.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # ---------------------------------------------------------------- 2. timeline
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True)
    for ax in (a1, a2):
        style(ax)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    lastLabel = None
    for r in runs:
        c = color[r["family"]]
        T = [p["clock"] for p in r["per_trial"]]
        rs = np.array([p["reach_s"] if p["reach_s"] else np.nan for p in r["per_trial"]])
        hit = np.array([p["hit"] for p in r["per_trial"]])
        alpha = 0.45 if conf(r) else 1.0
        a1.scatter(np.array(T)[hit], rs[hit], s=34, color=c, alpha=alpha, edgecolor=SURFACE, lw=1, zorder=3)
        if (~hit).any():
            a1.scatter(np.array(T)[~hit], np.full((~hit).sum(), 8.4), s=60, marker="x", color=c,
                                 alpha=alpha, lw=2, zorder=3)
        q = np.array([p["in22"] for p in r["per_trial"]]) * 100
        a2.plot(T, q, color=c, lw=1.2, alpha=0.35 * alpha)
        a2.scatter(T, q, s=24, color=c, alpha=alpha, edgecolor=SURFACE, lw=1, zorder=3)
        close = lastLabel is not None and (T[0] - lastLabel).total_seconds() < 240
        a1.text(T[0], 8.9 if close else 9.4, r["time"], fontsize=8, color=INK2, ha="left")
        lastLabel = T[0]
    day = dt.datetime.strptime(args.day, "%Y-%m-%d")
    for ev in args.events:
        when, text = ev.split("=", 1)
        parts = [day.replace(hour=int(p[:2]), minute=int(p[3:5])) for p in when.split("-")]
        for ax in (a1, a2):
            if len(parts) == 2:
                ax.axvspan(parts[0], parts[1], color="#8a8984", alpha=0.15, lw=0)
            else:
                ax.axvline(parts[0], color="#8a8984", lw=1.2, ls="--")
        a1.text(parts[0], 10.2, text, fontsize=8.5, color=INK2, ha="left", va="bottom")
    a1.set_ylim(0, 11)
    a1.set_ylabel("time to reach the target (s)", color=INK2)
    a1.set_title("Each trial over the afternoon: reach time (× = reach timed out at 8 s)", fontsize=11, loc="left")
    a2.set_ylabel("% of travel with direction\nwithin 22.5° of the goal", color=INK2)
    a2.set_ylim(0, 105)
    a2.set_title("Each trial: how often the decoded direction pointed at the goal", fontsize=11, loc="left")
    import matplotlib.dates as mdates
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.legend(handles=[Patch(color=color[f], label=f) for f in fams] +
               ([Patch(facecolor=SERIES[3], alpha=0.45, label="faded = not a fair test")] if args.confounded else []),
               loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(f"{out}_timeline.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # ---------------------------------------------------------------- 3. trajectories
    n = len(runs)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.6 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, r in zip(axes.flat, runs):
        c = color[r["family"]]
        for tgt in r["targets"].values():
            ax.add_patch(Circle(tgt, r["tol"], fill=False, color="#8a8984", lw=1))
        ax.add_patch(Circle((0, 0), r["tol"], fill=False, color="#8a8984", lw=1))
        for P, _, hit in r["paths"]:
            ax.plot(P[:, 0], P[:, 1], color=c if hit else "#c0392b", lw=1.1, alpha=0.75 if hit else 0.9,
                    ls="-" if hit else "--")
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(f"{r['time']}  {r['label']}\n{100 * r['hit']:.0f}% of {r['trials']} hit"
                     + ("  (not a fair test)" if conf(r) else ""), fontsize=9, loc="left", color=INK)
    fig.suptitle("Cursor paths while moving out to the target (solid = hit, red dashed = timed out)", fontsize=12,
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{out}_trajectories.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    for r in runs:
        print(f"{r['time']} {r['label']:45s} trials {r['trials']:2d} hit {100 * r['hit']:3.0f}% reach "
              f"{r['reach_s']:.2f}s in22 {100 * r['in22']:3.0f}% in45 {100 * r['in45']:3.0f}% toward "
              f"{r['toward']:.3f} eff {r['efficiency']:.2f} clicks {100 * r['clicks_in_clench']:.0f}% "
              f"false {r['false_clicks']} gain {r['gain']}")
    print(f"wrote {out}_scorecard.png, {out}_timeline.png, {out}_trajectories.png, {out}_summary.csv")


if __name__ == "__main__":
    main()
