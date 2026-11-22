"""
Direction-first training for the recurrent (and CNN) decoders, against the protocol of analysis/rnn_decoder.py.

    python analysis/rnn_direction.py run [--configs ...] [--seeds 0 1 2] [--workers 6]
    python analysis/rnn_direction.py report
    python analysis/rnn_direction.py save --config g_best_lead --calibration cal9 --pretrained-out models/x_pre.pt \
        --out models/x_ft_<stamp>.pt                       # a deployable checkpoint (RnnDecoder)
    python analysis/rnn_direction.py save --config g_best_lead --from models/x_pre.pt \
        --calibration subject0_<stamp> --out models/x_ft_<stamp>.pt   # a new day: fine-tune only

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
import os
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

OUT = Path(os.environ.get("RNN_DIRECTION_OUT", REPO / "Data" / "rnn_direction"))
TRAIN_CLOSED, VAL = ["cl4"], "cl8"
DIR_MSE, SPEED_FRAC = 0.25, 0.2
STAGE_EPOCHS = 60
EVAL_EVERY, EVAL_FROM = 5, 10
GRU = ("rnn", {"nHidden": 64})
GRU_SKIP = ("rnn", {"nHidden": 64, "skip": True})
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
    # lag ablation on the best GRU recipe (g_dir_stage_shuf): skip readout, labels one window ahead, both
    "g_best_skip": (GRU_SKIP, dict(loss="dir", closed="stage", shuffle=0.5)),
    "g_best_lead": (GRU, dict(loss="dir", closed="stage", shuffle=0.5, lead=1)),
    "g_best_skip_lead": (GRU_SKIP, dict(loss="dir", closed="stage", shuffle=0.5, lead=1)),
}
LAG_ABLATION = ["b_gru", "g_dir_stage_shuf", "g_best_skip", "g_best_lead", "g_best_skip_lead", "c_dir_stage"]
PLAIN = {"b_gru": "Old GRU (copies the scripted trajectory)",
         "g_dir_stage_shuf": "Best GRU so far (direction first + closed-loop stage + shuffled chunks)",
         "g_best_skip": "Best GRU + skip connection",
         "g_best_lead": "Best GRU + trained to predict one window ahead",
         "g_best_skip_lead": "Best GRU + skip connection + one window ahead",
         "c_dir_stage": "Best CNN (direction first + closed-loop stage), for reference"}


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


def fit(model, seqs, stats, epochs, lr, seed, recurrent, opt, val=None, speedThr=None, onEpoch=None):
    """
    Train in place on [(X (C,T), Y (2,T), mv, yc, isDir)]. Loss per window: MSE (standardized velocity) or, for
    isDir windows, (1 - cos) where the label speed exceeds speedThr plus DIR_MSE x MSE; plus the clench BCE.
    val: a closed-loop cache scored every EVAL_EVERY epochs (cosine to its ReFIT label); the best epoch is restored.
    onEpoch(epoch, mean training loss, model in eval mode) after each epoch.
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
        losses = []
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
            losses.append(float(loss))
        if onEpoch is not None:
            model.eval()
            onEpoch(epoch, float(np.mean(losses)), model)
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


def lead(seqs, n):
    """Training labels moved n windows earlier: the model at window t learns the velocity of window t + n (the
    last n windows repeat the final label). Scoring always uses the unshifted labels."""
    if not n:
        return seqs
    sh = lambda A: np.concatenate([A[..., n:], np.repeat(A[..., -1:], n, axis=-1)], axis=-1)  # noqa: E731
    return [(X, sh(Y), sh(M), c, *rest) for X, Y, M, c, *rest in seqs]


def delay_fine(label, pred):
    """Delay (ms) of the decoded speed behind the label speed: the cross-correlation peak over -6..15 windows,
    refined between windows by a parabola through the peak and its neighbours (so finer than one 50 ms window)."""
    sp, sph = np.hypot(*label.T), np.hypot(*pred.T)
    lags = np.arange(-6, 16)
    cc = np.array([np.corrcoef(sp[:len(sp) - k] if k >= 0 else sp[-k:], sph[k:] if k >= 0 else sph[:len(sph) + k])[0, 1]
                   for k in lags])
    i = int(np.argmax(cc))
    off = 0.0
    if 0 < i < len(cc) - 1:
        a, b, c = cc[i - 1], cc[i], cc[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den < 0 else 0.0
    return 50.0 * (lags[i] + off)


CURVE_OPEN, CURVE_CLOSED = ["cal8b", "cal9"], ["cl1903", "cl1916", "cl1552"]


def curve_recorder(stats, rows, stage):
    """onEpoch callback: training loss, and without any fine-tune, the new-day open-loop direction (within 45 deg)
    and delay, and the closed-loop cosine to the ReFIT label."""
    held = {k: rd.load(k) for k in CURVE_OPEN + CURVE_CLOSED}

    def onEpoch(epoch, loss, model):
        sc = []
        for k in CURVE_OPEN:
            c = held[k]
            V, _ = rd.predict(model, stats, c["X"].astype(np.float64))
            m = c["mv"].astype(bool)
            sc.append((lk.open_scores(c, V, None)["in45"], delay_fine(c["V"][m], V[m])))
        cl = [cos_to_goal(held[k], rd.predict(model, stats, held[k]["X"].astype(np.float64))[0]) for k in CURVE_CLOSED]
        rows.append({"stage": stage, "epoch": epoch + 1, "loss": loss, "open_in45": float(np.mean([s[0] for s in sc])),
                     "open_delay_ms": float(np.mean([s[1] for s in sc])), "closed_cos": float(np.mean(cl))})
    return onEpoch


def pretrain(cfg, seed, curves=None):
    (kind, _), opt = CONFIGS[cfg]
    recurrent = kind == "rnn"
    isDir = opt["loss"] == "dir"
    openSeqs = lead(tag(rd.pretrain_seqs({}), isDir), opt.get("lead", 0))
    closedSeqs = lead(tag(sum((et._closedSeqs(rd.load(k)) for k in TRAIN_CLOSED), []), False), opt.get("lead", 0))
    first = openSeqs + (closedSeqs if opt["closed"] == "mixed" else [])
    mu, sd = rd.input_stats(openSeqs + closedSeqs)
    Yall = np.hstack([s[1][:, s[2].astype(bool)] for s in openSeqs])
    stats = (mu, sd, Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8)
    thr = speed_threshold(openSeqs) if isDir else None
    val = rd.load(VAL) if opt.get("es") else None
    torch.manual_seed(seed)
    model = make_model(cfg, mu.shape[0])
    rec = (lambda s: curve_recorder(stats, curves, s)) if curves is not None else (lambda s: None)
    h1 = fit(model, first, stats, rd.EPOCHS, rd.LR, seed, recurrent, opt, val, thr, rec(1))
    h2 = []
    if opt["closed"] == "stage":
        h2 = fit(model, closedSeqs, stats, STAGE_EPOCHS, FINETUNE_LR, seed, recurrent, {**opt, "shuffle": 0}, val,
                 None, rec(2))
    return model, stats, thr, {"stage1": h1, "stage2": h2}


def finetune(cfg, model, stats, seqs, seed, thr):
    (kind, _), opt = CONFIGS[cfg]
    m = copy.deepcopy(model)
    seqs = lead(tag(seqs, opt["loss"] == "dir"), opt.get("lead", 0))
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
    curves = []
    model, stats, thr, hist = pretrain(cfg, seed, curves)
    res = {"config": cfg, "seed": seed, "history": hist, "curves": curves, "zero": {}, "ft_open": {}, "ft_closed": {}}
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
        mm = ch["mv"]
        res["ft_open"][k] = {**lk.open_scores(ch, Vh, None), "auc": rd.clench_auc(ch, Ph),
                             "delay_fine_ms": delay_fine(c["V"][mm], Vh[mm])}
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


def calibration_key(name):
    """A calibration given as a key of rnn_decoder.OPEN or as a kept session name (subject0_<stamp>, aligned with
    tools/align_session.py): its cache is built on first use."""
    if name not in rd.OPEN:
        rd.OPEN[name] = name
    et.OUT, et.OPEN = rd.OUT, rd.OPEN
    if not (rd.OUT / "cache" / f"{name}.npz").exists():
        print(et.prep_open(name), flush=True)
    if rd.FEAT != "base" and not (rd.OUT / "cache" / f"{name}__{rd.FEAT}.npz").exists():
        print(et.prep_feat(name, rd.FEAT), flush=True)
    return name


def save(args):
    """
    A deployable checkpoint (biogui RnnDecoder): the config's recipe trained (or --from a pretrained file), fine-tuned
    on the calibration with the config's open-loop loss, click threshold chosen on the calibration with each block
    held out (as rnn_decoder.py save). Writes --out and, when trained here, --pretrained-out (for later days).
    """
    import subprocess as sp
    from types import SimpleNamespace

    from analysis.clench_detect import REARM_WINDOWS, bestThreshold, clenchBursts

    (kind, _), opt = CONFIGS[args.config]
    if kind != "rnn":
        raise SystemExit("save writes recurrent checkpoints only")
    key = calibration_key(args.calibration)
    if args.from_:
        pre = torch.load(args.from_, weights_only=False)
        if pre["config"] != args.config:
            raise SystemExit(f"{args.from_} was trained as {pre['config']}, not {args.config}")
        model = RecurrentDecoder(**pre["rnn_config"])
        model.load_state_dict(pre["state_dict"])
        model.eval()
        stats, thrSpeed = tuple(np.asarray(s) for s in pre["stats"]), pre["speed_threshold"]
    else:
        model, stats, thrSpeed, _ = pretrain(args.config, args.seed)
        if args.pretrained_out:
            torch.save({"config": args.config, "seed": args.seed, "rnn_config": model.config,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "stats": [np.asarray(s) for s in stats], "speed_threshold": thrSpeed}, args.pretrained_out)
            print(f"saved {args.pretrained_out} (pretrained, before any fine-tune)")
    c = rd.load(key)
    nB = int(c["seg"].max()) + 1
    P = np.zeros(len(c["t"]))
    for b in range(nB):
        m, st = finetune(args.config, model, stats, rd.seqs_of(key, [x for x in range(nB) if x != b]), args.seed,
                         thrSpeed)
        P[c["seg"] == b] = rd.predict(m, st, c["X"].astype(np.float64))[1][c["seg"] == b]
    aligned = str(REPO / "Data" / "aligned" / f"{rd.OPEN[key]}_aligned.npz")
    env = SimpleNamespace(t_task=c["t"], kind=c["kind"], phase=c["phase"], target=c["target"])
    holdMs = 100
    holdN = int(round(holdMs / 1000 / et.BASE_SPEC["step_s"]))
    clickThr = bestThreshold(env, c["seg"], list(range(nB)), P, clenchBursts(aligned, et.DROP), holdN)
    model, (mu, sd, ymu, ysd) = finetune(args.config, model, stats, rd.seqs_of(key), args.seed, thrSpeed)
    spec = {**et.BASE_SPEC, **et.FEATS[rd.FEAT]}
    meta = json.loads(str(np.load(aligned)["meta"]))
    commit = sp.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sources = [rd.OPEN[k] for k in rd.TRAIN] + [rd.CLOSED[k] for k in TRAIN_CLOSED]
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "rnn_config": model.config,
        "outputs": ["vx", "vy", "clench"],
        **{k: torch.tensor(np.ravel(v), dtype=torch.float32) for k, v in dict(mu=mu, sd=sd, ymu=ymu, ysd=ysd).items()},
        "features": {"drop_channels": et.DROP, "channels": [ch for ch in range(16) if ch not in et.DROP],
                     "win_s": spec["win_s"], "step_s": spec["step_s"], "causal": True,
                     "running_level_tau_s": spec["level_tau_s"], "log": True, "highpass_hz": spec["highpass_hz"],
                     "lowpass_hz": spec["lowpass_hz"], "notch_hz": spec["notch_hz"], "n_harmonics": spec["n_harmonics"],
                     "ratios": spec["ratios"], "level_input": spec["level_input"], "bands": spec["bands"],
                     "td_features": spec["td_features"], "source": "live", "shared_norm": False,
                     "fs": float(meta["fs_estimated"])},
        "labels": {"kind": "open loop: planned cursor velocity, trained on direction (1 - cos) + 0.25 MSE; closed "
                           "loop: ReFIT-style intended velocity (MSE), a separate stage; clench",
                   "lag_ms": int(c["lag"]), "lead_windows": int(opt.get("lead", 0))},
        "clench": {"threshold": float(clickThr), "hold_ms": holdMs, "rearm_windows": REARM_WINDOWS},
        "training": {"config": args.config, "recipe": {k: v for k, v in opt.items()}, "sessions": sources,
                     "finetuned_on": rd.OPEN[key], "pretrained_from": args.from_, "epochs": rd.EPOCHS,
                     "stage_epochs": STAGE_EPOCHS, "seed": args.seed, "git_commit": commit,
                     "script": "analysis/rnn_direction.py save"},
    }, args.out)
    print(f"saved {args.out}: {args.config} seed {args.seed}, fine-tuned on {rd.OPEN[key]}, click threshold "
          f"{clickThr:.3f}")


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


SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # validated default categorical order


def lag_report(args):
    """Plain-language table and training-curve figure for the lag ablation (LAG_ABLATION)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cl = [r for k in rd.CALS for r in rd.CAL_FOR[k]]
    rows = {c: [json.loads(f.read_text()) for f in sorted((OUT / "preds").glob(f"{c}__s*.json"))] for c in LAG_ABLATION}
    rows = {c: rs for c, rs in rows.items() if rs}

    def per_seed(rs, sec, keys, f):
        return np.array([np.mean([r[sec][k][f] for k in keys]) for r in rs])

    def fmt(a, scale=1.0, d=0, unit=""):
        a = a * scale
        return f"{a.mean():.{d}f}{unit} (±{a.std():.{d}f})"

    head = ["Model", "Lag behind intended movement (ms)", "Direction within 22.5° of the target",
            "Direction within 45° of the target", "Reaches that point at the right target",
            "Direction on movements longer than 2 s (1 = perfect)", "Push toward the goal",
            "Decoded speed while holding still"]
    lines = ["# Why the GRU lags: skip connection and one-window-ahead training", "",
             "_Generated by `python analysis/rnn_direction.py lag-report`. Each number is the mean over 3 training "
             "seeds, with the spread across seeds (± one standard deviation) in brackets. Lag: measured on the new-day "
             "open-loop calibrations after the daily fine-tune (each block held out), from the delay of the decoded "
             "speed behind the intended speed, refined to finer than one 50 ms window. All other columns: the six "
             "closed-loop sessions decoded offline after the daily fine-tune, while the cursor was heading to a goal._",
             "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c, rs in rows.items():
        lines.append("| " + " | ".join([
            PLAIN[c], fmt(per_seed(rs, "ft_open", rd.CALS, "delay_fine_ms")),
            fmt(per_seed(rs, "ft_closed", cl, "cl_in22"), 100, 0, "%"),
            fmt(per_seed(rs, "ft_closed", cl, "cl_in45"), 100, 0, "%"),
            fmt(per_seed(rs, "ft_closed", cl, "cl_trials_ok"), 100, 0, "%"),
            fmt(per_seed(rs, "ft_closed", cl, "cos_long"), 1, 2),
            fmt(per_seed(rs, "ft_closed", cl, "toward"), 1, 2),
            fmt(per_seed(rs, "ft_open", rd.CALS, "still"), 1, 3)]) + " |")
    text = "\n".join(lines) + "\n"
    (OUT / "lag_report.md").write_text(text)
    print(text)

    panels = [("loss", "Training loss (lower = fits the training data better; the old GRU's loss and the\n"
                       "closed-loop stage's loss are defined differently, so compare shapes, not levels)"),
              ("open_in45", "New day, no fine-tune: share of time\nthe direction is within 45° of the target"),
              ("open_delay_ms", "New day, no fine-tune: lag behind\nthe intended movement (ms)"),
              ("closed_cos", "Closed loop, no fine-tune: agreement with\nthe direction to the goal (1 = perfect)")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    smooth = lambda y: np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, mode="valid")  # noqa: E731
    for ax, (key, title) in zip(axes.flat, panels):
        for i, (c, rs) in enumerate(rows.items()):
            Y = np.array([[row[key] for row in r["curves"]] for r in rs])
            x = np.arange(1, Y.shape[1] + 1)
            m = smooth(Y.mean(0))
            ref = c in ("b_gru", "c_dir_stage")
            ax.fill_between(x, smooth(Y.min(0)), smooth(Y.max(0)), color=SERIES[i], alpha=0.12, lw=0)
            ax.plot(x, m, color=SERIES[i], lw=2, ls="--" if ref else "-", label=PLAIN[c])
        ax.axvline(rd.EPOCHS + 0.5, color="#8a8984", lw=1, ls=":")
        ax.text(rd.EPOCHS + 2, 0.03, "closed-loop\nstage →", transform=ax.get_xaxis_transform(), va="bottom",
                fontsize=8, color="#52514e")
        ax.set_title(title, fontsize=10.5, loc="left", color="#0b0b0b")
        ax.set_xlabel("epoch", color="#52514e")
        ax.grid(color="#e4e3df", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#52514e")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Training curves, mean of 3 seeds (band = range across seeds, 5-epoch running mean). "
                 "Dashed = reference models", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    path = Path(args.figure) if args.figure else OUT / "lag_ablation_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report", "lag-report", "save"])
    ap.add_argument("--figure", help="lag-report: where to write the figure")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--config", help="save: the recipe (a recurrent CONFIGS entry)")
    ap.add_argument("--calibration", help="save: a key of rnn_decoder.OPEN or a kept session name, subject0_<stamp>")
    ap.add_argument("--seed", type=int, default=0, help="save: training seed")
    ap.add_argument("--from", dest="from_", help="save: a --pretrained-out file; skips pretraining (a new day)")
    ap.add_argument("--pretrained-out", help="save: also write the pretrained model, before any fine-tune")
    ap.add_argument("--out", help="save: the checkpoint to write")
    args = ap.parse_args()
    {"run": run, "report": report, "lag-report": lag_report, "save": save}[args.cmd](args)
