"""
Quickstart template for designing a new velocity decoder: a ridge baseline next to a
small PyTorch MLP, scored with leave-one-block-out on one session.

    python analysis/decoder_quickstart.py Data/aligned/subject0_<stamp>_aligned.npz --drop-channels 2 6 7

Features and labels follow analysis/velocity_models.py: causal envelopes (200 ms
trailing RMS every 50 ms, divided by the running level), current window plus 3 previous
ones, and planned cursor velocity (vx, vy) at t - lag. Blocks of 8 trials are the
folds; block 1 is excluded unless --include-block1. By default every block is held out
in turn; --test-block N holds out only block N (1-based) for a faster check.

Edit the MLP class below to try a new architecture. Inputs are standardized with
training-fold statistics only. Prints R^2 for vx and vy, plus speed R^2 and direction
while moving (raw and causally smoothed over 3 windows, as in velocity_models.py), and
writes the report and the held-out predictions to Data/analysis/<subject>_<stamp>_velocity/
(report_quickstart.json, predictions_quickstart.npz; plot the latter with
analysis/plot_trajectories.py --models ridge MLP CNN), and the MLP and CNN loss curves
per fold (losses_quickstart.npz; plot with analysis/plot_losses.py). --save-model PATH then
trains the CNN on all blocks used and saves a checkpoint (weights, architecture,
normalization, feature and label settings); load it with loadCnn(). --save-mlp PATH does
the same for the MLP. Inputs are standardized per channel, unless --shared-norm gives all
channels one mean and one SD, which keeps their relative amplitude.

The CNN class is a causal 1-D CNN over time: it sees log envelopes as (B, C, T)
sequences (no stacked history; its kernels provide the history) and outputs (B, 2, T).
Each block is one contiguous sequence (including the rest before its first trial); it
trains on random crops of --crop windows, with loss on trial windows only, and predicts
each held-out block in one pass over its whole sequence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.causal_check import running_level, velocity  # noqa: E402
from analysis.common import r2, ridge  # noqa: E402
from analysis.features import KIND_TRIAL, compute_envelopes  # noqa: E402,F401
from analysis.protocol import DEFAULT_LAGS_MS, choose_lag, lag_labels, load_envelopes  # noqa: E402
from analysis.velocity_models import HISTORY, scores, stack_history  # noqa: E402

SEED = 0


class MLP(nn.Module):
    """EDIT HERE: the network to try. Maps (n, nIn) standardized features to (n, 2) velocity."""

    def __init__(self, nIn: int, nHidden: int = 32):
        super().__init__()
        self.config = dict(nIn=nIn, nHidden=nHidden)
        self.net = nn.Sequential(
            nn.Linear(nIn, nHidden), nn.Tanh(),
            nn.Linear(nHidden, nHidden), nn.Tanh(),
            nn.Linear(nHidden, 2),
        )

    def forward(self, x):
        return self.net(x)


class CausalConv1d(nn.Conv1d):
    """Conv1d padded on the left only, so the output at window t uses inputs at windows <= t."""

    def __init__(self, nIn: int, nOut: int, kernel: int, dilation: int = 1):
        super().__init__(nIn, nOut, kernel, dilation=dilation)
        self.leftPad = (kernel - 1) * dilation

    def forward(self, x):
        return super().forward(nn.functional.pad(x, (self.leftPad, 0)))


class CNN(nn.Module):
    """
    EDIT HERE: the sequence network to try. Maps (B, C, T) standardized log envelopes to
    (B, 2, T) velocity, one output per window. Keep it causal (CausalConv1d, no centred
    padding or pooling across time) and keep T unchanged so outputs line up with labels.
    """

    def __init__(self, nCh: int, nHidden: int = 32, kernel: int = 3, dilations=(1, 2, 4, 8), dropout: float = 0.4):
        super().__init__()
        self.config = dict(nCh=nCh, nHidden=nHidden, kernel=kernel, dilations=list(dilations), dropout=dropout)
        self.inp = nn.Conv1d(nCh, nHidden, 1)
        # residual blocks of dilated causal convs: receptive field 1 + (kernel - 1) * sum(dilations) windows
        self.blocks = nn.ModuleList(
            nn.Sequential(
                CausalConv1d(nHidden, nHidden, kernel, d), 
                nn.GELU(), 
                nn.Dropout(dropout))
            for d in dilations
        )
        self.out = nn.Conv1d(nHidden, 2, 1)

    def forward(self, x):
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)


def pickDevice() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fitMlp(Xtr, Ytr, Xte, Yte, epochs, device, sharedNorm=False):
    """
    Train on standardized inputs/targets (training statistics only); return predictions for
    Xte and the loss after each epoch, (epochs, 2): training and held-out MSE in standardized
    units, both in eval mode. The held-out loss is for plotting only, never for choices. Also
    returns what a checkpoint needs: the trained model and the normalization statistics.
    """
    torch.manual_seed(SEED)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    if sharedNorm:
        mu, sd = np.full_like(mu, Xtr.mean()), np.full_like(sd, Xtr.std() + 1e-8)
    ymu, ysd = Ytr.mean(0), Ytr.std(0) + 1e-8
    toT = lambda A: torch.tensor(A, dtype=torch.float32, device=device)
    X, Y, Xt, Yt = toT((Xtr - mu) / sd), toT((Ytr - ymu) / ysd), toT((Xte - mu) / sd), toT((Yte - ymu) / ysd)
    model = MLP(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    g = torch.Generator().manual_seed(SEED)
    losses = []
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X), generator=g).split(256):
            idx = idx.to(device)
            opt.zero_grad()
            nn.functional.mse_loss(model(X[idx]), Y[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            losses.append([nn.functional.mse_loss(model(A), B).item() for A, B in ((X, Y), (Xt, Yt))])
    stats = {"mu": mu, "sd": sd, "ymu": ymu, "ysd": ysd}
    with torch.no_grad():
        return model(Xt).cpu().numpy() * ysd + ymu, np.array(losses), (model, stats)


def logInputs(env, ratios=False, tau_s=30.0, level=False):
    """
    Model inputs per window, (nWin, C): log(rms / running level). With ratios, minus the
    mean over channels at each window, i.e. the log of each channel over the geometric
    mean of all of them, which removes overall loudness and keeps the pattern across
    channels. With level too, that mean is appended as one more column, (nWin, C + 1).
    The live features (live_features.py, "ratios", "level_input") compute the same.
    """
    x = getattr(env, "x", None)
    if x is not None:  # live_envelopes: the live code's own inputs
        s = env.spec
        if (s["ratios"], s["level_input"], s["level_tau_s"]) != (ratios, ratios and level, tau_s):
            raise ValueError(f"these live envelopes were built with ratios={s['ratios']}, level_input="
                             f"{s['level_input']}, tau {s['level_tau_s']} s; asked for ratios={ratios}, level={level}")
        return x
    L = np.log(np.maximum(env.rms / running_level(env, tau_s)[:, None], 1e-9))  # clamp as live does
    if not ratios:
        return L
    m = L.mean(1, keepdims=True)
    return np.hstack([L - m, m]) if level else L - m


def blockSequences(env, F, Y, m):
    """
    Cut the full timeline into one contiguous sequence per block, for the CNN. Every
    window goes to the block of the next trial window, so a block's sequence starts
    with the rest before its first trial (input context); windows after the last trial
    go to the last block. Returns {block: (X (C, T), Y (2, T), scored (T,))}, where
    scored marks the windows in m. Within a block, scored windows are in the same
    order as the rows of m.
    """
    tIdx = np.nonzero(env.trial > 0)[0]
    seg = env.block[tIdx[np.minimum(np.searchsorted(tIdx, np.arange(len(F))), len(tIdx) - 1)]]
    return {b: (F[seg == b].T, Y[seg == b].T, m[seg == b]) for b in np.unique(env.block[m])}


def cutCrops(seqs, crop, g):
    """Each sequence cut into crops of `crop` windows from a random offset, right-padded (padding not scored)."""
    out = []
    for X, Y, M in seqs:
        T = X.shape[1]
        L = crop if crop and crop < T else T
        off = int(torch.randint(L, (1,), generator=g)) if L < T else 0
        for a in range(-off, T, L):
            a0, a1 = max(a, 0), min(a + L, T)
            pad = lambda A: nn.functional.pad(A[..., a0:a1], (0, L - (a1 - a0)))
            out.append((pad(X), pad(Y), pad(M)))
    return out


def fitCnn(train, test, epochs, crop, device, sharedNorm=False):
    """
    Train on standardized (C, T) sequences (training statistics only, per channel for
    inputs); loss on scored windows only. Returns predictions (nScored, 2) for each test
    sequence, run over the whole sequence at once, the loss after each epoch, (epochs, 2):
    training and held-out MSE in standardized units over whole sequences, in eval mode (the
    held-out loss is for plotting only, never for choices; nan when test is empty), and
    what a checkpoint needs: the trained model and the normalization statistics.
    """
    torch.manual_seed(SEED)
    Xall = np.hstack([X for X, _, _ in train])
    mu, sd = Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8
    if sharedNorm:
        mu, sd = np.full_like(mu, Xall.mean()), np.full_like(sd, Xall.std() + 1e-8)
    Yall =np.hstack([Y[:, M] for _, Y, M in train])
    ymu, ysd = Yall.mean(1, keepdims=True), Yall.std(1, keepdims=True) + 1e-8
    toT = lambda A: torch.tensor(A, dtype=torch.float32, device=device)
    seqs = [(toT((X - mu) / sd), toT((Y - ymu) / ysd), toT(M)) for X, Y, M in train]  # mask as float, so it pads
    model = CNN(Xall.shape[0]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    tests = [(toT((X - mu) / sd), toT((Y - ymu) / ysd), toT(M)) for X, Y, M in test]

    def seqLoss(S):
        """MSE over the scored windows of whole sequences."""
        if not S:
            return float("nan")
        err = torch.cat([((model(X[None])[0] - Y) ** 2).mean(0)[M > 0] for X, Y, M in S])
        return err.mean().item()

    g = torch.Generator().manual_seed(SEED)
    losses = []
    for _ in range(epochs):
        model.train()
        crops = cutCrops(seqs, crop, g)
        for idx in torch.randperm(len(crops), generator=g).split(16):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))  # (B, C, T), (B, 2, T), (B, T)
            opt.zero_grad()
            err = (model(X) - Y) ** 2
            err.mean(1)[M > 0].mean().backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            losses.append([seqLoss(seqs), seqLoss(tests)])
    with torch.no_grad():
        preds = [model(toT((X - mu) / sd)[None])[0].cpu().numpy()[:, M].T * ysd.T + ymu.T for X, _, M in test]
    stats = {"mu": mu[:, 0], "sd": sd[:, 0], "ymu": ymu[:, 0], "ysd": ysd[:, 0]}  # per channel / per axis
    return preds, np.array(losses), (model, stats)


FINETUNE_LR = 3e-4


def finetuneCnn(checkpoint, train, test, epochs, crop, device, lr=FINETUNE_LR):
    """
    Fine-tune a saved CNN (a --save-model checkpoint dict) on new (C, T) sequences, e.g. a
    short calibration session from another day. Inputs are re-standardized with the new
    data's mean and SD per channel; outputs keep the checkpoint's scale (ymu, ysd). All
    weights are trained, with a smaller step than fitCnn. Returns predictions (nScored, 2)
    for each test sequence and (model, stats) as fitCnn does.
    """
    torch.manual_seed(SEED)
    model = CNN(**checkpoint["cnn_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    Xall = np.hstack([X for X, _, _ in train])
    mu, sd = Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8
    ymu = np.asarray(checkpoint["ymu"], dtype=np.float64)[:, None]
    ysd = np.asarray(checkpoint["ysd"], dtype=np.float64)[:, None]
    toT = lambda A: torch.tensor(A, dtype=torch.float32, device=device)
    seqs = [(toT((X - mu) / sd), toT((Y - ymu) / ysd), toT(M)) for X, Y, M in train]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        model.train()
        crops = cutCrops(seqs, crop, g)
        for idx in torch.randperm(len(crops), generator=g).split(16):
            X, Y, M = (torch.stack(z) for z in zip(*(crops[i] for i in idx)))
            opt.zero_grad()
            ((model(X) - Y) ** 2).mean(1)[M > 0].mean().backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = [model(toT((X - mu) / sd)[None])[0].cpu().numpy()[:, M].T * ysd.T + ymu.T for X, _, M in test]
    stats = {"mu": mu[:, 0], "sd": sd[:, 0], "ymu": ymu[:, 0], "ysd": ysd[:, 0]}
    return preds, (model, stats)


def loadCnn(path, device="cpu"):
    """
    Load a checkpoint written by --save-model. Returns (model in eval mode, checkpoint dict).
    To decode: x = (log(rms / running level) - mu) / sd per channel, shape (1, C, T); the
    velocity is model(x)[0].T * ysd + ymu, (T, 2), one row per 50 ms window.
    analysis/decode_with_checkpoint.py does this for a whole aligned session.
    """
    ckpt = torch.load(path, map_location=device)
    model = CNN(**ckpt["cnn_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def loadMlp(path, device="cpu"):
    """
    Load a checkpoint written by --save-mlp. Returns (model in eval mode, checkpoint dict).
    To decode: x = (log(rms / running level), current window plus features["history"]
    previous ones - mu) / sd, shape (n, nIn); the velocity is model(x) * ysd + ymu, (n, 2).
    """
    ckpt = torch.load(path, map_location=device)
    model = MLP(**ckpt["mlp_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aligned")
    p.add_argument("--drop-channels", type=int, nargs="*", default=[])
    p.add_argument("--lag-ms", type=int,
                   help="fixed label lag (velocity of the cursor plan at t - lag); default: chosen inside the "
                        "training blocks of each fold from --lags-ms (analysis/protocol.py)")
    p.add_argument("--lags-ms", type=int, nargs="*", default=DEFAULT_LAGS_MS)
    p.add_argument("--features", choices=["live", "offline"], default="live",
                   help="live: built by the live decoder's code (default); offline: features.compute_envelopes")
    p.add_argument("--level", action="store_true", help="with --ratios: append the overall log level as an input")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--cnn-epochs", type=int, default=200)
    p.add_argument("--crop", type=int, default=128,
                   help="CNN training crop length in windows (50 ms each); 0 = whole block sequences")
    p.add_argument("--test-block", type=int, help="hold out only this block (1-based) instead of all")
    p.add_argument("--exclude-block1", action="store_true", help="leave block 1 out (default: all blocks)")
    p.add_argument("--out", help="output folder (default Data/analysis/<subject>_<stamp>_velocity)")
    p.add_argument("--save-model", metavar="PATH",
                   help="after scoring, train the CNN on all blocks used and save a checkpoint (.pt) here")
    p.add_argument("--save-mlp", metavar="PATH",
                   help="after scoring, train the MLP on all blocks used and save a checkpoint (.pt) here")
    p.add_argument("--highpass", type=float, default=20.0, help="high-pass cutoff (Hz)")
    p.add_argument("--lowpass", type=float, help="low-pass cutoff (Hz); default none")
    p.add_argument("--harmonics", type=int, default=8, help="number of 60 Hz harmonics notched (below Nyquist)")
    p.add_argument("--ratios", action="store_true",
                   help="channel ratios: subtract the mean over channels from the log envelopes at each window")
    p.add_argument("--shared-norm", action="store_true",
                   help="standardize inputs with one mean and one SD over all channels, not per channel")
    args = p.parse_args()

    device = pickDevice()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    env = load_envelopes(args.aligned, args.drop_channels, args.features, args.ratios, args.level, args.highpass,
                         args.lowpass, args.harmonics)
    L = logInputs(env, args.ratios, level=args.level)
    Xall = stack_history(L, HISTORY)  # current + 3 previous windows
    m = (env.kind == KIND_TRIAL) & ~(args.exclude_block1 & (env.block == 0)) & ~env.dropped
    lags = [args.lag_ms] if args.lag_ms is not None else args.lags_ms
    Ylag = lag_labels(env, lags)  # planned (vx, vy) at each lag
    X, blocks = Xall[m], env.block[m]

    folds = [args.test_block - 1] if args.test_block else list(np.unique(blocks))
    Y = np.full((m.sum(), 2), np.nan)  # labels at each fold's chosen lag
    pred = {name: np.full(Y.shape, np.nan) for name in ("ridge (log)", "MLP", "CNN")}
    losses = {"MLP": [], "CNN": []}  # per fold: (epochs, 2) training and held-out loss
    chosen = []
    for b in folds:
        tr, te = blocks != b, blocks == b
        lag = choose_lag(X, {k: v[m] for k, v in Ylag.items()}, blocks, tr)[0] if len(lags) > 1 else lags[0]
        chosen.append(lag)
        Yf = Ylag[lag][m]
        Y[te] = Yf[te]
        seqs = blockSequences(env, L, Ylag[lag], m)  # CNN input: (C, T) per block, no stacked history
        pred["ridge (log)"][te] = ridge(X[tr], Yf[tr], blocks[tr]).predict(X[te])
        pred["MLP"][te], loss, _ = fitMlp(X[tr], Yf[tr], X[te], Yf[te], args.epochs, device, args.shared_norm)
        losses["MLP"].append(loss)
        cnnPred, loss, _ = fitCnn([s for b2, s in seqs.items() if b2 != b], [seqs[b]], args.cnn_epochs, args.crop, device,
                                  args.shared_norm)
        pred["CNN"][te] = cnnPred[0]
        losses["CNN"].append(loss)
        print(f"  fold block {b + 1} done (lag {lag} ms)", flush=True)

    # The saved models: lag chosen on all the blocks used
    finalLag = choose_lag(X, {k: v[m] for k, v in Ylag.items()}, blocks, np.ones(len(X), bool))[0] \
        if len(lags) > 1 else lags[0]
    seqs = blockSequences(env, L, Ylag[finalLag], m)
    te = ~np.isnan(pred["ridge (log)"][:, 0])
    trials = env.trial[m][te]
    print(f"\ndevice {device}, {args.features} features, lags chosen {chosen} ms, held-out blocks {[int(b) + 1 for b in folds]}, "
          f"channels {env.channels}")
    print(f"  {'model':8s} {'vx':>6s} {'vy':>6s} {'speed':>6s} {'dir cos':>8s} {'dir<45°':>8s} | smoothed 3: "
          f"{'vx':>6s} {'vy':>6s} {'speed':>6s} {'dir<45°':>8s}")
    report = {"features": args.features, "lags_chosen_ms": chosen, "final_lag_ms": finalLag, "held_out_blocks": [int(b) + 1 for b in folds], "channels": env.channels,
              "shared_norm": args.shared_norm, "models": {}}
    for name, P in pred.items():
        s1, s3 = scores(Y[te], P[te], trials), scores(Y[te], P[te], trials, 3)
        report["models"][name] = {"raw": s1, "smoothed3": s3}
        print(f"  {name:8s} {s1['vx']:6.3f} {s1['vy']:6.3f} {s1['speed']:6.3f} {s1['direction_cos_moving']:8.2f} "
              f"{100 * s1['direction_within_45deg_moving']:7.0f}% |             {s3['vx']:6.3f} {s3['vy']:6.3f} "
              f"{s3['speed']:6.3f} {100 * s3['direction_within_45deg_moving']:7.0f}%")

    meta = json.loads(str(np.load(args.aligned)["meta"]))
    outDir = args.out or str(REPO / "Data" / "analysis" / f"{meta['subject']}_{meta['stamp']}_velocity")
    os.makedirs(outDir, exist_ok=True)
    with open(os.path.join(outDir, "report_quickstart.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    # Loss curves per fold, for analysis/plot_losses.py
    np.savez(os.path.join(outDir, "losses_quickstart.npz"), folds=np.array(folds) + 1,
             **{f"loss_{name}": np.array(L) for name, L in losses.items()})
    # Held-out predictions in velocity_models.py's format, for analysis/plot_trajectories.py
    sel = np.nonzero(m)[0][te]
    np.savez(
        os.path.join(outDir, "predictions_quickstart.npz"),
        t_task=env.t_task[sel], trial=trials, target=env.target[sel], phase=env.phase[sel], step_s=env.step_s,
        y_true=Y[te], y_scripted=Y[te], models=np.array(list(pred)),
        **{f"pred_{i}": P[te] for i, P in enumerate(pred.values())},
    )
    print(f"  wrote {outDir}")

    if args.save_model:
        _, _, (model, stats) = fitCnn(list(seqs.values()), [], args.cnn_epochs, args.crop, device, args.shared_norm)
        commit = os.popen(f"git -C {REPO} rev-parse --short HEAD").read().strip()
        os.makedirs(os.path.dirname(os.path.abspath(args.save_model)), exist_ok=True)
        torch.save({
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "cnn_config": model.config,
            **{k: torch.tensor(v, dtype=torch.float32) for k, v in stats.items()},  # tensors: loads with weights_only
            "features": {"drop_channels": args.drop_channels, "channels": env.channels, "win_s": env.win_s,
                         "step_s": env.step_s, "causal": True, "running_level_tau_s": 30.0, "log": True,
                         "highpass_hz": args.highpass, "lowpass_hz": args.lowpass, "notch_hz": 60.0,
                         "n_harmonics": args.harmonics, "ratios": args.ratios, "level_input": args.ratios and args.level,
                         "source": args.features, "start_scale": env.scale, "fs": env.fs},
            "labels": {"kind": "planned cursor velocity (vx, vy)", "lag_ms": finalLag},
            "training": {"session": f"{meta['subject']}_{meta['stamp']}", "blocks": [int(b) + 1 for b in seqs],
                         "epochs": args.cnn_epochs, "crop": args.crop, "seed": SEED, "git_commit": commit,
                         "cv_scores": report["models"]["CNN"]},
        }, args.save_model)
        print(f"  saved CNN checkpoint (trained on blocks {[int(b) + 1 for b in seqs]}) to {args.save_model}")

    if args.save_mlp:
        Yfin = Ylag[finalLag][m]
        _, _, (model, stats) = fitMlp(X, Yfin, X[:0], Yfin[:0], args.epochs, device, args.shared_norm)
        commit = os.popen(f"git -C {REPO} rev-parse --short HEAD").read().strip()
        os.makedirs(os.path.dirname(os.path.abspath(args.save_mlp)), exist_ok=True)
        torch.save({
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "mlp_config": model.config,
            **{k: torch.tensor(v, dtype=torch.float32) for k, v in stats.items()},  # tensors: loads with weights_only
            "features": {"drop_channels": args.drop_channels, "channels": env.channels, "win_s": env.win_s,
                         "step_s": env.step_s, "causal": True, "running_level_tau_s": 30.0, "log": True,
                         "highpass_hz": args.highpass, "lowpass_hz": args.lowpass, "notch_hz": 60.0,
                         "n_harmonics": args.harmonics, "ratios": args.ratios, "level_input": args.ratios and args.level,
                         "history": HISTORY, "source": args.features, "start_scale": env.scale, "fs": env.fs},
            "labels": {"kind": "planned cursor velocity (vx, vy)", "lag_ms": finalLag},
            "training": {"session": f"{meta['subject']}_{meta['stamp']}", "blocks": [int(b) + 1 for b in np.unique(blocks)],
                         "epochs": args.epochs, "seed": SEED, "git_commit": commit,
                         "cv_scores": report["models"]["MLP"]},
        }, args.save_mlp)
        print(f"  saved MLP checkpoint (trained on blocks {[int(b) + 1 for b in np.unique(blocks)]}) to {args.save_mlp}")


if __name__ == "__main__":
    main()
