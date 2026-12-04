"""
Results tables: subject0 in detail (open loop, closed loop), then every subject side by side.

    python final_presentation/scripts/results_tables.py

Inputs: results/models_summary.json (subject0 open loop, models.py "cnn"), results/calibration_curve.json,
results/everyone_open_loop.json (everyone.py), results/closed_loop_summary.json
(random-target runs), and the closed-loop session files themselves (sessions/<subject>_closed_loop).

Closed loop, per center-out trial: reached = the cursor reached the target and held it (older sessions
without the flag: outcome "hit" or "timeout_return"); returned = then came back to the centre and held;
time to target = go cue to first entry of the target, over reached targets; clicks on cue and false
clicks per minute: tools/summarize_clicks.py (clench decoders only).

Writes results/results_tables.json and figures/table_subject0_open, table_subject0_closed,
table_everyone_open, table_everyone_closed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO / "tools"))
from summarize_clicks import summarize  # noqa: E402

FINAL_DAY = ["2026-11-20_15-58-52", "2026-11-20_16-10-54", "2026-11-20_16-22-01", "2026-11-20_16-30-33"]
DASH = "—"


def hit(t):
    return t["target_hit"] if "target_hit" in t else t["outcome"] in ("hit", "timeout_return")


def ret(t):
    return t["returned"] if "returned" in t else t["outcome"] == "hit"


def centerOutRuns(subject: str) -> list[dict]:
    out = []
    for f in sorted((S.REPO / "sessions" / f"{subject}_closed_loop").iterdir()):
        s = json.loads(sorted(f.glob("*_session_*.json"))[0].read_text())
        c = s["config"]
        if not c["task"].startswith("center_out"):
            continue
        tr = s["trials"]
        try:
            k = summarize(s)
        except BaseException:  # not a clench decoder (summarize exits)
            k = None
        out.append({"run": f.name, "targets": c["nTargets"], "trials": len(tr), "hit": sum(map(hit, tr)),
                    "returned": sum(map(ret, tr)), "return_scored": "returned" in tr[0] or len(tr) == 0,
                    "reach": [t["reach_ms"] / 1000 for t in tr if t.get("reach_ms") and hit(t)],
                    "prompts": k["clench_phases"] if k else None, "clicked": k["hits"] if k else None,
                    "false": k["false"] if k else None, "minutes": k["task_minutes"] if k else None})
    return out


def pool(runs: list[dict]) -> dict:
    tr = sum(r["trials"] for r in runs)
    rs = [r for r in runs if r["return_scored"]]
    ck = [r for r in runs if r["prompts"] is not None]
    reach = [x for r in runs for x in r["reach"]]
    return {"runs": len(runs), "trials": tr, "hit": sum(r["hit"] for r in runs),
            "returned": sum(r["returned"] for r in rs), "return_trials": sum(r["hit"] for r in rs),
            "prompts": sum(r["prompts"] for r in ck), "clicked": sum(r["clicked"] for r in ck),
            "false": sum(r["false"] for r in ck), "click_minutes": sum(r["minutes"] for r in ck),
            "reach_median_s": float(np.median(reach)) if reach else None}


def closedRow(label: str, p: dict) -> list[str]:
    pct = lambda a, b: f"{a}/{b} ({100 * a / b:.0f}%)" if b else DASH  # noqa: E731
    return [label, f"{p['runs']}", pct(p["hit"], p["trials"]), pct(p["returned"], p["return_trials"]),
            f"{p['clicked']}/{p['prompts']}" if p["prompts"] else DASH,
            f"{p['false'] / p['click_minutes']:.2f}" if p["click_minutes"] else DASH,
            f"{p['reach_median_s']:.1f} s" if p["reach_median_s"] else DASH]


def main() -> None:
    R = S.RES
    models = json.loads((R / "models_summary.json").read_text())
    cnn = models["cnn"]["mean"]
    cal = json.loads((R / "calibration_curve.json").read_text())["mean_over_days"]
    cls = json.loads((R / "closed_loop_summary.json").read_text())
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731

    # ---------- subject0, open loop
    open0 = [["Same session (held-out trials)", pct(cnn["same_in22"]), f"{cnn['same_r2']:.2f}"],
             ["New day, no calibration", pct(cnn["newday_in22"]), f"{cnn['newday_r2']:.2f}"],
             ["New day, 8 calibration trials (1.5 min)", pct(cal["finetune_1"]["in22"]),
              f"{cal['finetune_1']['r2']:.2f}"],
             ["New day, 24 calibration trials (4.5 min)", pct(cal["finetune_3"]["in22"]),
              f"{cal['finetune_3']['r2']:.2f}"]]
    openHead = ["Test", "Direction accuracy\n(±22.5°)", "Velocity R²"]

    # ---------- subject0, closed loop
    runs0 = centerOutRuns("subject0")
    four0 = [r for r in runs0 if r["targets"] == 4]
    eight0 = [r for r in runs0 if r["targets"] == 8]
    final0 = [r for r in eight0 if r["run"] in FINAL_DAY]
    pur = cls["pursuit"]
    purHit, purN = sum(p["hits"] for p in pur), sum(p["targets"] for p in pur)
    closedHead = ["Task", "Runs", "Targets reached", "Returned\nto centre", "Clicks\non cue",
                  "False clicks\nper min", "Median time\nto target"]
    closed0 = [closedRow("Center-out, 4 targets", pool(four0)),
               closedRow("Center-out, 8 targets (all runs)", pool(eight0)),
               closedRow("Center-out, 8 targets (final day)", pool(final0)),
               ["Random targets", f"{len(pur)}", f"{purHit}/{purN} ({100 * purHit / purN:.0f}%)", DASH, DASH, DASH,
                f"{np.median([p['reach_s_median'] for p in pur]):.1f} s"]]

    # ---------- everyone, open loop
    ev = json.loads((R / "everyone_open_loop.json").read_text())
    evHead = ["Subject", "Task", "Trials", "Direction accuracy\n(±22.5°)", "Velocity R²",
              "Clenches\ndetected", "False clicks\nper min"]
    evOpen = []
    for subj, r in ev.items():
        m = r["mean"]
        clench = "click_hits" in m
        evOpen.append([f"Subject {subj[-1]}", f"{r['targets']} targets" + ("" if clench else ", no clench"),
                       f"{r['trials']}", pct(m["in22"]), f"{m['r2']:.2f}",
                       f"{m['click_hits']:.0f}/{m['click_bursts']:.0f}" if clench else DASH,
                       f"{m['click_false_per_min']:.2f}" if clench else DASH])

    # ---------- everyone, closed loop
    runs2 = centerOutRuns("subject2")
    evClosedHead = ["Subject", "Task", "Runs", "Targets reached", "Returned\nto centre", "Clicks\non cue",
                    "False clicks\nper min", "Median time\nto target"]
    evClosed = [["Subject 0"] + closedRow("4 targets", pool(four0)),
                ["Subject 0"] + closedRow("8 targets", pool(eight0)),
                ["Subject 1", "not tested live", DASH, DASH, DASH, DASH, DASH, DASH],
                ["Subject 2"] + closedRow("4 targets", pool(runs2))]

    tables = {"subject0_open": (openHead, open0), "subject0_closed": (closedHead, closed0),
              "everyone_open": (evHead, evOpen), "everyone_closed": (evClosedHead, evClosed)}
    (R / "results_tables.json").write_text(json.dumps({k: {"header": h, "rows": r} for k, (h, r) in tables.items()},
                                                      indent=1))
    notes = {
        "subject0_open": "Deployed CNN decoder. Same session: each block of 8 trials held out in turn (64 trials). "
                         "New day: Nov 18 and 19, mean of the two. Chance for direction: 12.5%.",
        "subject0_closed": "Live: the user steers the cursor with the decoder. Returns were not scored in the first "
                           "4-target run. Random targets: the run advances only on a click.",
        "everyone_open": "Same protocol for everyone: the deployed CNN trained on that subject's one recording, each "
                         "block of 8 trials held out in turn, 3 seeds. Chance for direction: 12.5%.",
        "everyone_closed": "Subject 2's runs were stopped early (10, 13 and 17 of 32 trials).",
    }
    for name, (h, rows) in tables.items():
        figure(name, h, rows, notes[name])
        print(name)
        for r in [h] + rows:
            print("  " + " | ".join(x.replace("\n", " ") for x in r))


def figure(name: str, head: list[str], rows: list[list[str]], note: str) -> None:
    """A plain three-rule table (top, under the header, bottom), regular weight, left-aligned first column."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "svg.fonttype": "none"})
    fs = 13
    # column widths from the longest line in each column (characters), first column wider
    lens = [max(max(len(line) for line in str(c).split("\n")) for c in col) for col in zip(head, *rows)]
    w = np.array([max(l, 6) for l in lens], float)
    w[0] += 2
    x = np.r_[0, np.cumsum(w)] / w.sum()
    rowH, headH = 0.42, 0.72
    H = headH + rowH * len(rows) + 0.55
    fig = plt.figure(figsize=(max(9.5, 0.118 * w.sum() + 1), H))
    ax = fig.add_axes([0.02, 0, 0.96, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(H, 0)
    top = 0.12
    ax.plot([0, 1], [top, top], color="black", lw=1.2)
    for j, h in enumerate(head):
        if j == 0:
            ax.text(x[0], top + headH / 2, h, ha="left", va="center", fontsize=fs)
        else:
            ax.text((x[j] + x[j + 1]) / 2, top + headH / 2, h, ha="center", va="center", fontsize=fs)
    y = top + headH
    ax.plot([0, 1], [y, y], color="black", lw=0.7)
    for r in rows:
        for j, c in enumerate(r):
            ax.text(x[0] if j == 0 else (x[j] + x[j + 1]) / 2, y + rowH / 2, c, ha="left" if j == 0 else "center",
                    va="center", fontsize=fs)
        y += rowH
    ax.plot([0, 1], [y, y], color="black", lw=1.2)
    ax.text(0, y + 0.1, note, ha="left", va="top", fontsize=10.5, color="0.3", wrap=True)
    S.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(S.FIG / f"table_{name}.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
