"""
Do diagonal directions follow from training on the cardinal ones? On an 8-target session with
the clench phase, leave one block of 8 trials out at a time and train the clench CNN two ways:

- all:        velocity labels on every direction of the other blocks
- cardinals:  velocity labels only on right, up, left, down (targets 1, 3, 5, 7); the diagonal
              trials stay in the sequences as input context, unlabelled

Both add the --extra sessions (e.g. 4-target sessions) to training. Then each held-out
direction is scored: windows of the move-out phase whose decoded direction is within ±22.5° /
±45° of the target, median angle error, and reach trials whose mean decoded direction is
nearest the right one of the 8 targets.

    python analysis/diagonal_test.py Data/aligned/subject0_<stamp>_aligned.npz --extra <4-target aligned ...> \
        --drop-channels 2 6 7 [--level-ratios]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.clench_detect import IGNORE, clenchSequences, fitClenchCnn  # noqa: E402
from analysis.decoder_quickstart import SEED, pickDevice  # noqa: E402
from biogui.modules.center_out.schedule import targetPosition  # noqa: E402

MOVE_OUT = 3
CARDINALS = (1, 3, 5, 7)
NAMES = {1: "right", 2: "up-right", 3: "up", 4: "up-left", 5: "left", 6: "down-left", 7: "down", 8: "down-right"}


def angleDeg(a, b):
    """Angle between rows of a and b, degrees."""
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def scoreByTarget(env, P, mv, nTargets=8):
    """Per target: move-out windows within ±22.5° / ±45° of the target, median error, reach trials right."""
    dirs = {k: np.array(targetPosition(k, nTargets, 1.0)) for k in range(1, nTargets + 1)}
    out = {}
    for k in range(1, nTargets + 1):
        s = mv & (env.phase == MOVE_OUT) & (env.target == k) & ~np.isnan(P[:, 0])
        if not s.any():
            continue
        err = angleDeg(P[s], np.repeat(dirs[k][None], s.sum(), 0))
        ok = n = 0
        for tr in np.unique(env.trial[s]):
            m = P[s & (env.trial == tr)].mean(0)
            ok += max(dirs, key=lambda d: float(np.dot(m, dirs[d]))) == k
            n += 1
        out[k] = {"in22": 100 * float(np.mean(err < 22.5)), "in45": 100 * float(np.mean(err < 45)),
                  "median_err": float(np.median(err)), "trials_ok": ok, "trials": n}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aligned", help="8-target session with the clench phase")
    p.add_argument("--extra", nargs="*", default=[], help="more aligned sessions, training only")
    p.add_argument("--drop-channels", type=int, nargs="*", default=[])
    p.add_argument("--lag-ms", type=int, default=250)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--level-ratios", action="store_true", help="as clench_detect.py --level-ratios")
    p.add_argument("--out", help="JSON report (default Data/analysis/<subject>_<stamp>_diagonal.json)")
    args = p.parse_args()

    device = pickDevice()
    feat = {"ratios": args.level_ratios, "level_input": args.level_ratios}
    sharedNorm = not args.level_ratios
    d = clenchSequences(args.aligned, args.drop_channels, args.lag_ms, feat)
    env, seqs, blocks, mv, seg = d["env"], d["seqs"], d["blocks"], d["mv"], d["seg"]
    extra = []
    for path in args.extra:
        e = clenchSequences(path, args.drop_channels, args.lag_ms, feat)
        if e["env"].channels != env.channels:
            sys.exit(f"{path}: channels differ")
        extra += list(e["seqs"].values())
    cardinal = np.isin(env.target, CARDINALS)
    print(f"device {device}; {len(blocks)} blocks; extra sessions {len(args.extra)} ({len(extra)} blocks)", flush=True)

    P = {c: np.full((len(env.t_task), 2), np.nan) for c in ("all", "cardinals")}
    for b in blocks:
        others = [x for x in blocks if x != b]
        for cond in P:
            train = []
            for x in others:
                X, Y, M, yc = seqs[x]
                if cond == "cardinals":
                    M = M & cardinal[seg == x]
                train.append((X, Y, M, yc))
            torch.manual_seed(SEED)
            X, Y, _, yc = seqs[b]
            allWin = np.ones(X.shape[1], bool)  # predict every window of the held-out block
            [(v, _)], _ = fitClenchCnn(train + extra, [(X, Y, allWin, np.full_like(yc, IGNORE))], args.epochs,
                                       args.crop, device, 1.0, sharedNorm)
            P[cond][seg == b] = v
        print(f"  block {b + 1} done", flush=True)

    report = {"session": args.aligned, "extra": args.extra, "level_ratios": args.level_ratios, "scores": {}}
    print(f"\nheld-out move-out windows by direction: within ±22.5° / ±45°, median error, reach trials right")
    print(f"  {'':11s}" + "".join(f"{c:>34s}" for c in P))
    scores = {c: scoreByTarget(env, P[c], mv) for c in P}
    report["scores"] = scores
    for k in range(1, 9):
        row = f"  {NAMES[k]:11s}"
        for c in P:
            s = scores[c].get(k)
            row += (f"{s['in22']:9.0f}% {s['in45']:5.0f}% {s['median_err']:6.0f}° {s['trials_ok']:3d}/{s['trials']:<3d}"
                    if s else f"{'-':>34s}")
        print(row)
    for group, ks in (("cardinals", CARDINALS), ("diagonals", (2, 4, 6, 8))):
        row = f"  {group:11s}"
        for c in P:
            ss = [scores[c][k] for k in ks if k in scores[c]]
            row += (f"{np.mean([s['in22'] for s in ss]):9.0f}% {np.mean([s['in45'] for s in ss]):5.0f}% "
                    f"{np.median([s['median_err'] for s in ss]):6.0f}° {sum(s['trials_ok'] for s in ss):3d}/"
                    f"{sum(s['trials'] for s in ss):<3d}")
        print(row)

    meta = json.loads(str(np.load(args.aligned)["meta"]))
    out = Path(args.out or REPO / "Data" / "analysis" / f"{meta['subject']}_{meta['stamp']}_diagonal.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
