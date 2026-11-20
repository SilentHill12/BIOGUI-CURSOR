"""
Direction-first training for the recurrent (and CNN) decoders, against the protocol of analysis/rnn_decoder.py.

    python analysis/rnn_direction.py run [--configs ...] [--seeds 0 1 2] [--workers 6]
    python analysis/rnn_direction.py report

Why (analysis/RNN_RESULTS.md, training-curve section): the recurrent decoders fit the scripted open-loop task's
2 s minimum-jerk velocity profile through their state. Their training loss drops below the CNN's while held-out loss
rises, and in closed loop they fall behind the CNN mostly in movements longer than 2 s, where that template no longer
holds. Within an open-loop move phase the label's direction is constant and only its magnitude follows the template,
so the training changes are:

  loss "dir"   open-loop windows: (1 - cos(decoded, label)) where the label speed is > 20 % of its maximum, plus
               DIR_MSE x the usual velocity MSE (keeps a scale and zero output at rest), plus the clench BCE.
               Closed-loop ReFIT windows always use the plain MSE: there the label is the trajectory to regress.
  closed       "mixed": the ReFIT closed-loop runs trained together with the open loop (as rnn_decoder's *_cl);
               "stage": open loop first, then a second stage on the closed-loop runs only (MSE, lr 3e-4).
  shuffle p    with probability p a training crop is rebuilt from chunks of 8-40 windows (0.4-2 s) taken at random
               from the batch, so time since movement onset stops predicting the label (the state carries over
               chunk boundaries, as it would live).
  es           early stopping: every 5 epochs from epoch 10, the cosine between decoded velocity and the ReFIT label
               on the held-out closed-loop run 2026-11-17 16:31 (cl8); the best epoch is kept (both stages).

Data: as rnn_decoder.py, except that cl8 is held out for validation in every config here (closed-loop training uses
2026-11-17 15:44, cl4, only), including the baselines rerun under this split (b_*). Tests are identical: the new-day
calibrations without fine-tuning, the day's calibration fine-tune with each block held out, and the closed-loop runs
after it decoded offline. The daily fine-tune uses the config's open-loop loss (direction-first configs fine-tune
with "dir"). Extra closed-loop scores: mean cosine to the ReFIT label, and that cosine for movements going on for
more than 2 s (past the open-loop template). Writes Data/rnn_direction/{preds,report.md}.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import analysis.eight_target as et  # noqa: E402
import analysis.latent_kalman as lk  # noqa: E402
import analysis.rnn_decoder as rd  # noqa: E402
from analysis.clench_detect import IGNORE, ClenchCNN  # noqa: E402
from analysis.decoder_quickstart import FINETUNE_LR, cutCrops  # noqa: E402
from analysis.recurrent import RecurrentDecoder  # noqa: E402

OUT = REPO / "Data" / "rnn_direction"
TRAIN_CLOSED, VAL = ["cl4"], "cl8"
DIR_MSE, SPEED_FRAC = 0.25, 0.2
STAGE_EPOCHS = 60
EVAL_EVERY, EVAL_FROM = 5, 10
GRU = ("rnn", {"nHidden": 64})
CNN = ("cnn", {"dilations": (1, 2, 4, 8, 16, 32)})

# name: (model, options)
CONFIGS = {
    "b_gru": (GRU, dict(loss="mse", closed="mixed")),
    "b_cnn": (CNN, dict(loss="mse", closed="mixed")),
    "g_dir_mix": (GRU, dict(loss="dir", closed="mixed")),
    "g_dir_stage": (GRU, dict(loss="dir", closed="stage")),
    "g_dir_stage_shuf": (GRU, dict(loss="dir", closed="stage", shuffle=0.5)),
    "g_dir_stage_shuf_es": (GRU, dict(loss="dir", closed="stage", shuffle=0.5, es=True)),
    "g_mse_stage_shuf_es": (GRU, dict(loss="mse", closed="stage", shuffle=0.5, es=True)),
    "g_mse_mix_es": (GRU, dict(loss="mse", closed="mixed", es=True)),
    "c_dir_stage": (CNN, dict(loss="dir", closed="stage")),
    "c_dir_stage_shuf_es": (CNN, dict(loss="dir", closed="stage", shuffle=0.5, es=True)),
}


def make_model(cfg, nIn):
    (kind, kw), _ = CONFIGS[cfg]
    return ClenchCNN(nIn, **kw) if kind == "cnn" else RecurrentDecoder(nIn, **kw)


def tag(seqs, isDir):
    """Attach the loss kind to each (X, Y, M, c) sequence."""
    return [(*s, isDir) for s in seqs]


def chunk_shuffle(X, Y, M, g, p):
    """Rebuild each crop with probability p from random chunks (8-40 windows) of the batch's crops."""
    B, _, L = X.shape
    X, Y, M = X.clone(), Y.clone(), M.clone()
    src = (X.clone(), Y.clone(), M.clone())
    for b in range(B):
        if float(torch.rand(1, generator=g)) >= p:
            continue
        t = 0
        while t < L:
            n = min(int(torch.randint(8, 41, (1,), generator=g)), L - t)
            j = int(torch.randint(B, (1,), generator=g))
            a = int(torch.randint(L - n + 1, (1,), generator=g))
            for D, S in zip((X, Y, M), src):
                D[b, :, t:t + n] = S[j, :, a:a + n]
            t += n
    return X, Y, M


def fit(model, seqs, stats, epochs, lr, seed, recurrent, opt, val=None, speedThr=None):
    """
    Train in place on [(X (C,T), Y (2,T), mv, yc, isDir)]. Loss per window: MSE (standardized velocity) or, for
    isDir windows, (1 - cos) where the label speed exceeds speedThr plus DIR_MSE x MSE; plus the clench BCE.
    val: a closed-loop cache scored every EVAL_EVERY epochs (cosine to its ReFIT label); the best epoch is restored.
    """
    mu, sd, ymu, ysd = stats
    yc = np.hstack([s[3] for s in seqs])
    posWeight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    T = lambda A: torch.tensor(A, dtype=torch.float32)  # noqa: E731
    data = [(T((X - mu) / sd), T(np.vstack([(Y - ymu) / ysd, np.maximum(c, 0)[None]])),
             T(np.vstack([M, c != IGNORE, np.full(M.shape, float(d))]))) for X, Y, M, c, d in seqs]
    ymuT, ysdT = T(ymu)[None], T(ysd)[None]  # (1, 2, 1)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=rd.WD)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posWeight), reduction="none")
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    best, bestScore, history = None, -np.inf, []
    for epoch in range(epochs):
        model.train()
        crops = cutCrops(data, rd.CROP, g)
        for idx in torch.randperm(len(crops), generator=g).split(rd.BATCH):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))
            if opt.get("shuffle"):
                X, Y, M = chunk_shuffle(X, Y, M, g, opt["shuffle"])
            if recurrent:
                M = M.clone()
                M[:, :2, :rd.BURN] = 0
            mvm, mc, isDir = M[:, 0] > 0, M[:, 1] > 0, M[:, 2] > 0
            if not mvm.any():
                continue
            optim.zero_grad()
            out = model(X)
            se = ((out[:, :2] - Y[:, :2]) ** 2).mean(1)  # (B, L)
            w = torch.where(isDir, torch.full_like(se, DIR_MSE), torch.ones_like(se))
            loss = (se * w)[mvm].sum() / mvm.sum()
            if speedThr is not None and isDir.any():
                P, L = out[:, :2] * ysdT + ymuT, Y[:, :2] * ysdT + ymuT  # m/s-like units, angles as labelled
                fast = mvm & isDir & (L.norm(dim=1) > speedThr)
                if fast.any():
                    cos = (P * L).sum(1) / (P.norm(dim=1) * L.norm(dim=1) + 1e-6)
                    loss = loss + (1 - cos)[fast].sum() / mvm.sum()
            if mc.any():
                loss = loss + bce(out[:, 2], Y[:, 2])[mc].mean() / posWeight
            loss.backward()
            if recurrent:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        if val is not None and epoch + 1 >= EVAL_FROM and (epoch + 1) % EVAL_EVERY == 0:
            model.eval()
            s = val_cos(model, stats, val)
            history.append((epoch + 1, s))
            if s > bestScore:
                bestScore, best = s, copy.deepcopy(model.state_dict())
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    return history


def val_cos(model, stats, c):
    V, _ = rd.predict(model, stats, c["X"].astype(np.float64))
    return cos_to_goal(c, V)


def cos_to_goal(c, V, mask=None):
    m = c["moving"] if mask is None else c["moving"] & mask
    Y = c["Yrefit"][m]
    v = V[m]
    return float(np.mean((v * Y).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(Y, axis=1) + 1e-9)))


def time_in_phase(c):
    ph, tr = c["phase"], c["trial"]
    start = np.r_[True, (ph[1:] != ph[:-1]) | (tr[1:] != tr[:-1])]
    k = np.zeros(len(ph), int)
    for i in range(1, len(ph)):
        k[i] = 0 if start[i] else k[i - 1] + 1
    return k


def speed_threshold(seqs):
    sp = np.hstack([np.hypot(*Y[:, M.astype(bool)]) for X, Y, M, c, d in seqs if d])
    return SPEED_FRAC * float(sp.max())


def pretrain(cfg, seed):
    (kind, _), opt = CONFIGS[cfg]
    recurrent = kind == "rnn"
    isDir = opt["loss"] == "dir"
    openSeqs = tag(rd.pretrain_seqs({}), isDir)
    closedSeqs = tag(sum((et._closedSeqs(rd.load(k)) for k in TRAIN_CLOSED), []), False)
    first = openSeqs + (closedSeqs if opt["closed"] == "mixed" else [])
    mu, sd = rd.input_stats(openSeqs + closedSeqs)
    Yall = np.hstack([s[1][:, s[2].astype(bool)] for s in openSeqs])
    stats = (mu, sd, Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8)
    thr = speed_threshold(openSeqs) if isDir else None
    val = rd.load(VAL) if opt.get("es") else None
    torch.manual_seed(seed)
    model = make_model(cfg, mu.shape[0])
    h1 = fit(model, first, stats, rd.EPOCHS, rd.LR, seed, recurrent, opt, val, thr)
    h2 = []
    if opt["closed"] == "stage":
        h2 = fit(model, closedSeqs, stats, STAGE_EPOCHS, FINETUNE_LR, seed, recurrent, {**opt, "shuffle": 0}, val)
    return model, stats, thr, {"stage1": h1, "stage2": h2}


def finetune(cfg, model, stats, seqs, seed, thr):
    (kind, _), opt = CONFIGS[cfg]
    m = copy.deepcopy(model)
    seqs = tag(seqs, opt["loss"] == "dir")
    mu, sd = rd.input_stats(seqs)
    st = (mu, sd, stats[2], stats[3])
    fit(m, seqs, st, max(rd.FT_EPOCHS_PER_6_BLOCKS * 6 // len(seqs), 1), FINETUNE_LR, seed, kind == "rnn",
        {**opt, "shuffle": 0}, None, thr)
    return m, st


def run_job(cfg, seed):
    out = OUT / "preds" / f"{cfg}__s{seed}.json"
    if out.exists():
        return f"{out.name}: exists"
    torch.set_num_threads(2)
    t0 = time.time()
    model, stats, thr, hist = pretrain(cfg, seed)
    res = {"config": cfg, "seed": seed, "history": hist, "zero": {}, "ft_open": {}, "ft_closed": {}}
    preds = {}
    for k in rd.CALS:
        c = rd.load(k)
        V, P = rd.predict(model, stats, c["X"].astype(np.float64))
        res["zero"][k] = {**lk.open_scores(c, V, None), "auc": rd.clench_auc(c, P)}
        nB = int(c["seg"].max()) + 1
        Vh, Ph, has = np.zeros_like(V), np.zeros_like(P), np.zeros(len(V), bool)
        for b in range(nB):
            m, st = finetune(cfg, model, stats, rd.seqs_of(k, [x for x in range(nB) if x != b]), seed, thr)
            v, p = rd.predict(m, st, c["X"].astype(np.float64))
            held = c["seg"] == b
            Vh[held], Ph[held], has[held] = v[held], p[held], True
        ch = {**c, "mv": c["mv"].astype(bool) & has, "yc": np.where(has, c["yc"], IGNORE)}
        res["ft_open"][k] = {**lk.open_scores(ch, Vh, None), "auc": rd.clench_auc(ch, Ph)}
        m, st = finetune(cfg, model, stats, rd.seqs_of(k), seed, thr)
        for r in rd.CAL_FOR[k]:
            cr = rd.load(r)
            v, _ = rd.predict(m, st, cr["X"].astype(np.float64))
            long_ = time_in_phase(cr) >= 40
            res["ft_closed"][r] = {**lk.closed_scores(cr, v), "cos": cos_to_goal(cr, v),
                                   "cos_long": cos_to_goal(cr, v, long_), "speed": float(np.mean(np.hypot(*v[cr["moving"]].T)))}
            preds[r] = v
    res["train_s"] = time.time() - t0
    np.savez_compressed(OUT / "preds" / f"{cfg}__s{seed}.npz", **{k: v.astype(np.float32) for k, v in preds.items()})
    out.write_text(json.dumps(res, indent=1))
    return f"{out.name}: {res['train_s']:.0f} s"


def _job(a):
    try:
        return run_job(*a)
    except Exception as e:  # noqa: BLE001
        import traceback
        return f"{a}: FAILED {e!r}\n{traceback.format_exc()}"


def run(args):
    import multiprocessing as mp
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for c in args.configs for s in args.seeds]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(_job, jobs):
            print(msg, flush=True)


def report(args):
    rows = {}
    for cfg in CONFIGS:
        rs = [json.loads(f.read_text()) for f in sorted((OUT / "preds").glob(f"{cfg}__s*.json"))]
        if rs:
            rows[cfg] = rs
    mean = lambda rs, sec, key, f: float(np.mean([np.mean([r[sec][k][f] for k in key]) for r in rs]))  # noqa: E731
    cl = [r for k in rd.CALS for r in rd.CAL_FOR[k]]
    lines = ["# Direction-first training: results", "",
             "_Generated by `python analysis/rnn_direction.py report`; protocol in the module docstring. Means over "
             "seeds; open-loop columns averaged over the three new-day calibrations, closed-loop columns over the six "
             "closed-loop runs (fine-tuned on the day's calibration, decoded offline)._", "",
             "| config | seeds | new day ±45° | new day vx/vy R² | ft ±45° | ft vx/vy R² | ft still | ft delay ms | "
             "closed ±22.5° | closed ±45° | trials ok | cos | cos >2 s | toward goal | speed |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cfg, rs in rows.items():
        z, f = rd.CALS, rd.CALS
        lines.append(
            f"| {cfg} | {len(rs)} | {100 * mean(rs, 'zero', z, 'in45'):.0f}% | {mean(rs, 'zero', z, 'vx'):.2f} / "
            f"{mean(rs, 'zero', z, 'vy'):.2f} | {100 * mean(rs, 'ft_open', f, 'in45'):.0f}% | "
            f"{mean(rs, 'ft_open', f, 'vx'):.2f} / {mean(rs, 'ft_open', f, 'vy'):.2f} | "
            f"{mean(rs, 'ft_open', f, 'still'):.3f} | {mean(rs, 'ft_open', f, 'delay_ms'):.0f} | "
            f"{100 * mean(rs, 'ft_closed', cl, 'cl_in22'):.0f}% | {100 * mean(rs, 'ft_closed', cl, 'cl_in45'):.0f}% | "
            f"{100 * mean(rs, 'ft_closed', cl, 'cl_trials_ok'):.0f}% | {mean(rs, 'ft_closed', cl, 'cos'):.3f} | "
            f"{mean(rs, 'ft_closed', cl, 'cos_long'):.3f} | {mean(rs, 'ft_closed', cl, 'toward'):.3f} | "
            f"{mean(rs, 'ft_closed', cl, 'speed'):.3f} |")
    lines += ["", "Early-stopping epochs (stage 1 / stage 2, per seed):", ""]
    for cfg, rs in rows.items():
        if CONFIGS[cfg][1].get("es"):
            ep = []
            for r in rs:
                b = [max(h, key=lambda t: t[1])[0] if h else "-" for h in (r["history"]["stage1"], r["history"]["stage2"])]
                ep.append(f"{b[0]}/{b[1]}")
            lines.append(f"- {cfg}: {', '.join(ep)}")
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    {"run": run, "report": report}[args.cmd](args)
