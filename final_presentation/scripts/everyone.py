"""
Open-loop results for every subject on ONE protocol, so the subjects can be compared.

    python final_presentation/scripts/everyone.py run [--seeds 0 1 2] [--device mps]
    python final_presentation/scripts/everyone.py report

Each subject's main open-loop recording (the longest one, 64-65 trials):
- subject0 2026-11-17 16:07, 8 targets, clench cued
- subject1 2026-11-05 15:39, 8 targets, no clench cue
- subject2 2026-11-09 18:29, 4 targets, clench cued
The deployed CNN (channel ratios + loudness inputs, receptive field ~1.5 s, clench output) is trained
leave-one-block-out on that recording ALONE (no other sessions, unlike models.py, which adds subject0's
two 2026-11-08 sessions), 3 seeds, scored like models.py: direction within 22.5 deg on moving windows,
velocity R^2, reach trials whose mean decoded direction points at the right target, and clicks (live rule)
when the session cued clenches. Same channels dropped for everyone (2, 6, 7: dead / noisy on the headset).

Writes results/everyone_cache/<subject>/, results/everyone_preds/, results/everyone_open_loop.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO))
sys.path.insert(0, str(S.REPO / "analysis"))
sys.path.insert(0, str(S.REPO / "tools"))
import eight_target as E  # noqa: E402

SUBJECTS = {"subject0": "subject0_2026-11-17_16-07-15", "subject1": "subject1_2026-11-05_15-39-36",
            "subject2": "subject2_2026-11-09_18-29-27"}
PREDS = S.RES / "everyone_preds"
KW = {"dilations": E.D8}


def use(subject: str) -> None:
    E.SUBJECT = subject
    E.OUT = S.RES / "everyone_cache" / subject
    E.OPEN = {"ol8": SUBJECTS[subject]}
    (E.OUT / "cache").mkdir(parents=True, exist_ok=True)


def run(subject: str, seed: int, device) -> str:
    use(subject)
    if not (E.OUT / "cache" / "ol8.npz").exists():
        print(E.prep_open("ol8"), flush=True)
    out = PREDS / f"{subject}__s{seed}.npz"
    if out.exists():
        return f"{out.name}: exists"
    t0 = time.time()
    ol8 = E._load("ol8")
    nB = int(ol8["seg"].max()) + 1
    n = len(ol8["t"])
    pred, clench, y = np.full((n, 2), np.nan), np.full(n, np.nan), np.full((n, 2), np.nan)
    for b in range(nB):
        lag = int(ol8["fold_lags"][b])
        tr = E._openSeqs(ol8, lag, [x for x in range(nB) if x != b])
        te = ol8["seg"] == b
        model, stats = E.train(tr, KW, seed, device)
        v, pc = E.predict(model, stats, ol8["X"][te].T.astype(np.float64), device)
        pred[te], clench[te] = v, pc
        y[te] = ol8["Y"][list(ol8["lag_grid"]).index(lag)][te]
    PREDS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, pred=pred.astype(np.float32), clench=clench.astype(np.float32), y=y.astype(np.float32))
    return f"{out.name}: {time.time() - t0:.0f} s"


def score(subject: str, f) -> dict:
    import models as M

    use(subject)
    ol8 = E._load("ol8")
    P, Y = f["pred"].astype(np.float64), f["y"].astype(np.float64)
    s = E.score_ol8(ol8, P, Y, [int(x) for x in ol8["fold_lags"]])
    out = {"r2": float((s["vx"] + s["vy"]) / 2), "in22": s["in22"], "in45": s["in45"], "trials_ok": s["trials_ok"]}
    if (ol8["yc"] == 1).any():
        out.update({f"click_{k}": v for k, v in M.clickScore(ol8, f["clench"].astype(np.float64)).items()})
    return out


def report() -> dict:
    import glob

    res = {}
    for subject, name in SUBJECTS.items():
        files = sorted(glob.glob(str(PREDS / f"{subject}__s*.npz")))
        if not files:
            continue
        per = [score(subject, np.load(x)) for x in files]
        use(subject)
        ol8 = E._load("ol8")
        res[subject] = {"session": name, "targets": int(len(ol8["target_positions"])),
                        "trials": int(ol8["trial"].max()), "blocks": int(ol8["seg"].max()) + 1,
                        "seeds": len(per), "mean": {k: float(np.mean([p[k] for p in per])) for k in per[0]},
                        "sd": {k: float(np.std([p[k] for p in per])) for k in per[0]}}
    (S.RES / "everyone_open_loop.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v["mean"] | {"targets": v["targets"]} for k, v in res.items()}, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--subjects", nargs="*", default=list(SUBJECTS))
    r.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    r.add_argument("--device", default="mps")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "run":
        import torch

        dev = torch.device(a.device)
        for s in a.subjects:
            for seed in a.seeds:
                print(run(s, seed, dev), flush=True)
    else:
        report()


if __name__ == "__main__":
    main()
