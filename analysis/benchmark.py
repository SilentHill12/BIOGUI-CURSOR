"""
Fair decoder benchmark: every model on the same features, folds, label lag and normalization,
on every aligned open-loop session, with several seeds, plus an offline closed-loop replay.

    python analysis/benchmark.py prep                     # features + labels + lags, cached
    python analysis/benchmark.py run --gpus 5 6 --workers-per-gpu 8
    python analysis/benchmark.py report                   # scores, tables, plots

Protocol (analysis/protocol.py):
- features: the live decoder's code (live_features.LiveFeatures run packet by packet over the
  recording, calibrated on the START screen), channels 2, 6, 7 dropped, the deployed inputs:
  log(envelope / running level) as channel ratios plus the overall level (14 inputs);
- folds: leave-one-block-out, blocks of 8 trials (block 1 included; a final odd trial joins
  the last block). Sessions with 2 blocks (calibration runs) are reported apart;
- label: planned cursor velocity at (window time - lag), trial windows not lost to headset
  gaps. The lag is chosen per fold inside the training blocks only (ridge, inner
  leave-one-block-out, 150-550 ms) and then shared by every model in that fold;
- normalization: per input and per output axis, from the training blocks only;
- training (all neural models): AdamW lr 1e-3, weight decay 1e-3, 200 epochs, random crops
  of 128 windows, batch 16, MSE on scored windows; seeds 0-4.

Models (all causal except `cnn_noncausal`, which sees ~0.75 s of the future and is an upper
bound only; `cnn_offlinefeat` is the deployed CNN trained on features.compute_envelopes and
tested on live features, i.e. the previous train/deploy mismatch):
  ridge, mlp (current + 3 previous windows), cnn (the deployed one: kernel 3, dilations 1-8,
  receptive field 31 windows = 1.55 s), cnn_h64 (64 channels), cnn_d16 (dilations to 16: 63
  windows, 3.1 s), cnn_k5 (kernel 5: 61 windows), cnn_drop02 (dropout 0.2), gru, cnn_d32
  (dilations to 32: 127 windows, 6.3 s), cnn_d16_k5 (125 windows), cnn_noncausal, cnn_offlinefeat

Closed-loop replay: each held-out trial's decoded velocity, from move-out onset to the end of
the target hold plus the fold's label lag, drives biogui's DecodedSource (gain 1, smoothing 1) at 60 Hz from the centre,
with no dead zone (the deployed 0.1 dead zone takes 0.1/s off the speed at every frame, so
even the true velocity stops ~0.17 short of the target; a subject in closed loop pushes
harder, replayed EMG cannot) and, as a second column, with it. The `oracle` row replays the
labels themselves and must acquire every target. Reported: acquired (within 0.12 for
500 ms), endpoint error, and the direction of the cursor's
displacement at the end of move-out (correct = nearest of the session's targets). The EMG was
recorded open loop, so the subject never saw this cursor: a proxy, not closed-loop
performance.

Writes Data/benchmark/{cache,preds}/ and Data/benchmark/report/ (results.json, summary.md,
figures).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "Data" / "benchmark"
DROP = [2, 6, 7]
LAGS = list(range(150, 901, 50))
SEEDS = [0, 1, 2, 3, 4]
EPOCHS, CROP, BATCH = 200, 128, 16
TOL, ACQUIRE_S, FRAME_S = 0.12, 0.5, 1 / 60
GAIN, DEAD_ZONE = 1.0, 0.1
MODELS = ["ridge", "mlp", "cnn", "cnn_h64", "cnn_d16", "cnn_k5", "cnn_drop02", "gru", "cnn_d32", "cnn_d16_k5",
          "cnn_noncausal", "cnn_offlinefeat"]


# ================================================================ prep

def _segments(trial, kind):
    """Block of 8 trials of each window (the next trial's block); a final odd trial joins the last block."""
    tIdx = np.nonzero(trial > 0)[0]
    nBlocks = max(1, int(trial.max()) // 8)
    block = np.where(trial > 0, (trial - 1) // 8, -1)
    seg = block[tIdx[np.minimum(np.searchsorted(tIdx, np.arange(len(trial))), len(tIdx) - 1)]]
    return np.minimum(seg, nBlocks - 1), nBlocks


def prep_one(aligned: str) -> str:
    from analysis.decoder_quickstart import logInputs
    from analysis.features import KIND_TRIAL
    from analysis.protocol import choose_lag, lag_labels, load_envelopes
    from analysis.velocity_models import HISTORY, stack_history

    meta = json.loads(str(np.load(aligned)["meta"]))
    name = f"{meta['subject']}_{meta['stamp']}"
    out = OUT / "cache" / f"{name}.npz"
    if out.exists():
        return f"{name}: cached"
    d = np.load(aligned)
    sess = {}
    for src in ("live", "offline"):
        env = load_envelopes(aligned, DROP, src, ratios=True, level=True)
        X = logInputs(env, ratios=True, level=True)
        seg, nBlocks = _segments(env.trial, env.kind)
        Y = np.stack(list(lag_labels(env, LAGS).values()))
        m = (env.kind == KIND_TRIAL) & ~env.dropped
        idx = np.clip(np.searchsorted(d["t_task"], env.t_task), 0, len(d["t_task"]) - 1)
        sess[src] = dict(X=X.astype(np.float32), t=env.t_task, kind=env.kind, trial=env.trial, target=env.target,
                         phase=env.phase, seg=seg, m=m, Y=Y.astype(np.float32),
                         tx=d["target_x"][idx], ty=d["target_y"][idx])
        if src == "live":
            stats = env.stats
    # Lag per held-out block, from the live features' training blocks (inner CV by block, or by groups
    # of 4 trials when only one training block is left)
    L = sess["live"]
    Xh = stack_history(L["X"].astype(np.float64), HISTORY)[L["m"]]
    segM, trialM = L["seg"][L["m"]], L["trial"][L["m"]]
    Ys = {lag: L["Y"][i][L["m"]] for i, lag in enumerate(LAGS)}
    lags = []
    for b in range(int(L["seg"].max()) + 1):
        tr = segM != b
        groups = segM if len(np.unique(segM[tr])) >= 2 else (trialM - 1) // 4
        lags.append(choose_lag(Xh, Ys, groups, tr)[0])
    sessionJson = glob.glob(str(REPO / "sessions" / meta["subject"] / meta["stamp"] / "*_cursor_session_*.json"))[0]
    with open(sessionJson, encoding="utf-8") as fh:
        session = json.load(fh)
    cfg = session["config"]
    np.savez_compressed(out, lags=np.array(lags), lag_grid=np.array(LAGS), name=name,
                        hold_target_ms=cfg["phases_ms"]["holdTarget"], move_out_ms=cfg["phases_ms"]["moveOut"],
                        target_positions=np.array(list(session["targetPositions"].values()), dtype=float), live_stats=json.dumps(stats),
                        **{f"{s}_{k}": v for s, a in sess.items() for k, v in a.items()})
    return f"{name}: {int(L['seg'].max()) + 1} blocks, lags {lags}, {L['m'].sum()} scored windows, live {stats}"


# ================================================================ models

def build(name: str, nIn: int):
    import torch
    from torch import nn
    from analysis.decoder_quickstart import CNN, CausalConv1d

    class MLPseq(nn.Module):
        """The MLP on the current + 3 previous windows, as a causal conv (kernel 4) so it trains like the CNNs."""

        def __init__(self, nIn, nHidden=32):
            super().__init__()
            self.net = nn.Sequential(CausalConv1d(nIn, nHidden, 4), nn.Tanh(), nn.Conv1d(nHidden, nHidden, 1),
                                     nn.Tanh(), nn.Conv1d(nHidden, 2, 1))

        def forward(self, x):
            return self.net(x)

    class GRU(nn.Module):
        def __init__(self, nIn, nHidden=64):
            super().__init__()
            self.inp = nn.Conv1d(nIn, nHidden, 1)
            self.gru = nn.GRU(nHidden, nHidden, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(nHidden, 2)

        def forward(self, x):
            h, _ = self.gru(self.inp(x).transpose(1, 2))
            return self.out(self.drop(h)).transpose(1, 2)

    class NonCausalCNN(CNN):
        """The deployed CNN with centred padding: each output sees as many future windows as past ones."""

        def __init__(self, nCh, **kw):
            super().__init__(nCh, **kw)
            for blk in self.blocks:
                c = blk[0]
                c.leftPad = 0
                c.padding = ((c.kernel_size[0] - 1) * c.dilation[0] // 2,)

    return {
        "mlp": lambda: MLPseq(nIn),
        "cnn": lambda: CNN(nIn),
        "cnn_offlinefeat": lambda: CNN(nIn),
        "cnn_h64": lambda: CNN(nIn, nHidden=64),
        "cnn_d16": lambda: CNN(nIn, dilations=(1, 2, 4, 8, 16)),
        "cnn_k5": lambda: CNN(nIn, kernel=5),
        "cnn_d32": lambda: CNN(nIn, dilations=(1, 2, 4, 8, 16, 32)),
        "cnn_d16_k5": lambda: CNN(nIn, kernel=5, dilations=(1, 2, 4, 8, 16)),
        "cnn_drop02": lambda: CNN(nIn, dropout=0.2),
        "gru": lambda: GRU(nIn),
        "cnn_noncausal": lambda: NonCausalCNN(nIn),
    }[name]()


def fit_predict_seq(name, train, test, seed, device):
    """train/test: lists of (X (C, T), Y (2, T), M (T,)). Returns predictions (T, 2) for each test sequence."""
    import torch
    from analysis.decoder_quickstart import cutCrops

    torch.manual_seed(seed)
    Xall = np.hstack([X for X, _, _ in train])
    mu, sd = Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8
    Yall = np.hstack([Y[:, M] for _, Y, M in train])
    ymu, ysd = Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8
    toT = lambda A: torch.tensor(A, dtype=torch.float32, device=device)  # noqa: E731
    seqs = [(toT((X - mu) / sd), toT((Y - ymu) / ysd), toT(M)) for X, Y, M in train]
    model = build(name, Xall.shape[0]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        crops = cutCrops(seqs, CROP, g)
        for idx in torch.randperm(len(crops), generator=g).split(BATCH):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))
            opt.zero_grad()
            ((model(X) - Y) ** 2).mean(1)[M > 0].mean().backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return [model(toT((X - mu) / sd)[None])[0].cpu().numpy().T * ysd.T + ymu.T for X, _, _ in test]


def run_job(cachePath: str, model: str, seed: int, device) -> str:
    from analysis.common import ridge
    from analysis.velocity_models import HISTORY, stack_history

    c = np.load(cachePath)
    name = str(c["name"])
    out = OUT / "preds" / f"{name}__{model}__s{seed}.npz"
    if out.exists():
        return f"{out.name}: exists"
    t0 = time.time()
    L = {k[5:]: c[k] for k in c.files if k.startswith("live_")}
    O = {k[8:]: c[k] for k in c.files if k.startswith("offline_")}
    nB = int(L["seg"].max()) + 1
    P = np.full((len(L["t"]), 2), np.nan, dtype=np.float64)
    Ytrue = np.full((len(L["t"]), 2), np.nan)
    for b in range(nB):
        li = list(c["lag_grid"]).index(int(c["lags"][b]))
        Y, te = L["Y"][li], L["seg"] == b
        Ytrue[te] = Y[te]
        if model == "ridge":
            Xh = stack_history(L["X"].astype(np.float64), HISTORY)
            tr = (L["seg"] != b) & L["m"]
            segTr = L["seg"][tr]
            groups = segTr if len(np.unique(segTr)) >= 2 else (L["trial"][tr] - 1) // 4
            P[te] = ridge(Xh[tr], Y[tr], groups).predict(Xh[te])
            continue
        src = O if model == "cnn_offlinefeat" else L
        Ysrc = src["Y"][li]
        train = [(src["X"][src["seg"] == k].T.astype(np.float64), Ysrc[src["seg"] == k].T, src["m"][src["seg"] == k])
                 for k in range(nB) if k != b]
        test = [(L["X"][te].T.astype(np.float64), Y[te].T, L["m"][te])]
        P[te] = fit_predict_seq(model, train, test, seed, device)[0]
    np.savez_compressed(out, pred=P.astype(np.float32), y=Ytrue.astype(np.float32))
    return f"{out.name}: {time.time() - t0:.0f} s"


# ================================================================ scoring and closed-loop replay

def velocity_scores(Y, P, trial):
    from analysis.velocity_models import scores
    return scores(Y, P, trial)


def replay(c, P, deadZone=0.0):
    """Closed-loop proxy over every held-out non-idle trial. Returns per-trial dicts."""
    from biogui.modules.center_out.sources import DecodedSource

    L = {k[5:]: c[k] for k in c.files if k.startswith("live_")}
    targets = np.array(c["target_positions"])
    holdS = float(c["hold_target_ms"]) / 1000
    res = []
    for tr in np.unique(L["trial"][L["trial"] > 0]):
        w = np.nonzero((L["trial"] == tr) & np.isin(L["phase"], (3, 4)))[0]
        if not len(w) or not np.isfinite(L["tx"][w[0]]):
            continue  # idle trial
        tx, ty = float(L["tx"][w[0]]), float(L["ty"][w[0]])
        # the labels trail the screen by the fold's lag, so the window does too: move-out onset to
        # the end of the target hold + lag
        lag = float(c["lags"][L["seg"][w[0]]]) / 1000
        tMoveEnd = L["t"][w][L["phase"][w] == 3][-1] + lag
        w = np.nonzero((L["t"] >= L["t"][w[0]]) & (L["t"] <= L["t"][w[-1]] + lag))[0]
        t, v = L["t"][w], P[w]
        t0 = t[0] - 0.05
        src = DecodedSource(GAIN, deadZone, 1)
        src.setLive(True)
        src.position(t0)
        frames = np.arange(t0, t[-1] + 1e-9, FRAME_S)
        k, xy = 0, []
        for f in frames:
            while k < len(t) and t[k] <= f:
                src.setVelocity(*map(float, v[k]))
                k += 1
            xy.append(src.position(f))
        xy = np.array(xy)
        dist = np.hypot(xy[:, 0] - tx, xy[:, 1] - ty)
        inside = dist <= TOL
        run, best = 0, 0
        for i in inside:
            run = run + 1 if i else 0
            best = max(best, run)
        pe = xy[np.searchsorted(frames, tMoveEnd) - 1]
        nearest = int(np.argmin(np.hypot(targets[:, 0] - pe[0], targets[:, 1] - pe[1])))
        trueT = int(np.argmin(np.hypot(targets[:, 0] - tx, targets[:, 1] - ty)))
        ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(pe[1], pe[0]) - np.arctan2(ty, tx))))))
        res.append({"trial": int(tr), "reached": bool(inside.any()), "acquired": best * FRAME_S >= ACQUIRE_S,
                    "end_error": float(dist[-1]), "dir_correct": nearest == trueT and np.hypot(*pe) > 0.1,
                    "angle_error_deg": float(ang)})
    return res


def report(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon

    rep = OUT / "report"
    rep.mkdir(parents=True, exist_ok=True)
    rows = {}
    for cp in sorted(glob.glob(str(OUT / "cache" / "*.npz"))):
        c = np.load(cp)
        name = str(c["name"])
        L = {k[5:]: c[k] for k in c.files if k.startswith("live_")}
        m = L["m"]
        nB = int(L["seg"].max()) + 1
        for model in ["oracle"] + MODELS:
            per = []
            for seed in ([0] if model in ("ridge", "oracle") else SEEDS):
                f = OUT / "preds" / f"{name}__{'cnn' if model == 'oracle' else model}__s{seed}.npz"
                if not f.exists():
                    continue
                p = np.load(f)
                P, Y = p["pred"].astype(np.float64), p["y"].astype(np.float64)
                if model == "oracle":  # the labels themselves: checks the replay, should reach every target
                    P = np.nan_to_num(Y)
                s = velocity_scores(Y[m], P[m], L["trial"][m])
                r = replay(c, P)
                rDz = replay(c, P, DEAD_ZONE)
                s.update({"reached": np.mean([x["reached"] for x in r]), "acquired": np.mean([x["acquired"] for x in r]),
                          "acquired_deadzone": np.mean([x["acquired"] for x in rDz]),
                          "end_error_deadzone": float(np.median([x["end_error"] for x in rDz])),
                          "dir_correct": np.mean([x["dir_correct"] for x in r]),
                          "end_error": float(np.median([x["end_error"] for x in r])),
                          "angle_error_deg": float(np.median([x["angle_error_deg"] for x in r])), "n_trials": len(r)})
                per.append(s)
            if per:
                keys = per[0].keys()
                rows.setdefault(name, {"blocks": nB, "lags": c["lags"].tolist(), "live_stats": json.loads(str(c["live_stats"])),
                                       "models": {}})
                rows[name]["models"][model] = {
                    "mean": {k: float(np.mean([q[k] for q in per])) for k in keys},
                    "sd_over_seeds": {k: float(np.std([q[k] for q in per])) for k in keys}, "n_seeds": len(per)}
    with open(rep / "results.json", "w") as fh:
        json.dump(rows, fh, indent=1)

    main = [n for n, r in rows.items() if r["blocks"] >= 6]
    calib = [n for n, r in rows.items() if r["blocks"] < 6]
    metrics = [("vx", "R² vx"), ("vy", "R² vy"), ("speed", "R² speed"), ("direction_within_45deg_moving", "dir<45°"),
               ("acquired", "sim acquired"), ("end_error", "sim end err"), ("dir_correct", "sim dir ok"),
               ("acquired_deadzone", "sim acq. (dz 0.1)")]

    def table(names, title):
        lines = [f"### {title} ({len(names)} sessions; mean over sessions of the seed mean)", "",
                 "| model | " + " | ".join(h for _, h in metrics) + " | Δ mean R² vs cnn (wins/n, Wilcoxon p) |",
                 "|---|" + "---|" * (len(metrics) + 1)]
        base = [np.mean([rows[n]["models"]["cnn"]["mean"][k] for k in ("vx", "vy")]) for n in names]
        for model in ["oracle"] + MODELS:
            have = [n for n in names if model in rows[n]["models"]]
            if len(have) < len(names):
                continue
            vals = [np.mean([rows[n]["models"][model]["mean"][k] for n in names]) for k, _ in metrics]
            cell = []
            for (k, _), v in zip(metrics, vals):
                cell.append(f"{100 * v:.0f}%" if k in ("direction_within_45deg_moving", "reached", "acquired",
                                                       "dir_correct", "acquired_deadzone") else f"{v:.3f}")
            mine = [np.mean([rows[n]["models"][model]["mean"][k] for k in ("vx", "vy")]) for n in names]
            dlt = np.array(mine) - np.array(base)
            if model in ("cnn", "oracle"):
                comp = "—"
            else:
                try:
                    pv = wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
                except ValueError:
                    pv = float("nan")
                comp = f"{dlt.mean():+.3f} ({(dlt > 0).sum()}/{len(dlt)}, p={pv:.2g})"
            lines.append(f"| {model} | " + " | ".join(cell) + f" | {comp} |")
        return lines

    md = ["# Decoder benchmark", "", "Protocol: see analysis/benchmark.py docstring. Velocity R² pooled over held-out "
          "blocks per session; 'sim' = open-loop EMG replayed through DecodedSource (gain 1, dead zone 0.1).", ""]
    md += table(main, "Main sessions (≥6 blocks)") + [""]
    if calib:
        md += table(calib, "Short calibration sessions (2 blocks)") + [""]
    md += ["### Per session, mean R² (vx, vy)", "", "| session | lags (ms) | " + " | ".join(MODELS) + " |",
           "|---|---|" + "---|" * len(MODELS)]
    for n in main + calib:
        cells = []
        for model in MODELS:
            q = rows[n]["models"].get(model)
            cells.append(f"{np.mean([q['mean']['vx'], q['mean']['vy']]):.3f}±{np.mean([q['sd_over_seeds']['vx'], q['sd_over_seeds']['vy']]):.3f}"
                         if q else "")
        md.append(f"| {n} | {','.join(map(str, rows[n]['lags']))} | " + " | ".join(cells) + " |")
    (rep / "summary.md").write_text("\n".join(md) + "\n")

    # Figure: per-session mean R² per model
    fig, ax = plt.subplots(figsize=(11, 4.5))
    names = main + calib
    for i, model in enumerate(MODELS):
        ys = [np.mean([rows[n]["models"][model]["mean"][k] for k in ("vx", "vy")]) if model in rows[n]["models"]
              else np.nan for n in names]
        ax.plot(np.arange(len(names)) + (i - len(MODELS) / 2) * 0.06, ys, "o", label=model, ms=5)
    ax.set_xticks(range(len(names)), [n.replace("_2026-", "\n") for n in names], fontsize=7)
    ax.set_ylabel("held-out R², mean of vx and vy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=5)
    fig.tight_layout()
    fig.savefig(rep / "r2_per_session.png", dpi=130)
    print("\n".join(md))


# ================================================================ CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--aligned", nargs="*", default=sorted(glob.glob(str(REPO / "Data" / "aligned" / "*_aligned.npz"))))
    p.add_argument("--procs", type=int, default=12)
    r = sub.add_parser("run")
    r.add_argument("--gpus", nargs="+", default=["0"])
    r.add_argument("--workers-per-gpu", type=int, default=6)
    r.add_argument("--models", nargs="*", default=MODELS)
    w = sub.add_parser("worker")
    w.add_argument("--jobs", required=True)
    w.add_argument("--index", type=int, required=True)
    w.add_argument("--stride", type=int, required=True)
    sub.add_parser("report")
    args = ap.parse_args()

    if args.cmd == "prep":
        from multiprocessing import get_context
        (OUT / "cache").mkdir(parents=True, exist_ok=True)
        with get_context("spawn").Pool(args.procs) as pool:
            for msg in pool.imap_unordered(prep_one, args.aligned):
                print(msg, flush=True)
    elif args.cmd == "run":
        (OUT / "preds").mkdir(parents=True, exist_ok=True)
        jobs = [(cp, mo, s) for mo in args.models for cp in sorted(glob.glob(str(OUT / "cache" / "*.npz")))
                for s in ([0] if mo == "ridge" else SEEDS)]
        jf = OUT / "jobs.json"
        jf.write_text(json.dumps(jobs))
        n = len(args.gpus) * args.workers_per_gpu
        procs = []
        for i in range(n):
            gpu = args.gpus[i % len(args.gpus)]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
            log = open(OUT / f"worker_{i}.log", "w")
            procs.append(subprocess.Popen([sys.executable, __file__, "worker", "--jobs", str(jf), "--index", str(i),
                                           "--stride", str(n)], env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"{len(jobs)} jobs on {n} workers (GPUs {args.gpus}); logs in {OUT}/worker_*.log", flush=True)
        codes = [p.wait() for p in procs]
        print("worker exit codes", codes)
    elif args.cmd == "worker":
        import torch
        torch.set_num_threads(2)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        jobs = json.loads(Path(args.jobs).read_text())
        for cp, mo, s in jobs[args.index :: args.stride]:
            print(run_job(cp, mo, s, device), flush=True)
    else:
        report(args)


if __name__ == "__main__":
    main()
