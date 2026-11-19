"""
Latent Kalman decoders: training a featurizer for a Kalman filter, and co-training both.

    python analysis/latent_kalman.py prep
    python analysis/latent_kalman.py run [--configs cnn f1_white f2a ...] [--seeds 0 1 2]
    python analysis/latent_kalman.py report

Question: a causal CNN turns the EMG features into a latent vector z_t; a Kalman filter (KF)
observes z_t: s_t = A s_{t-1} + w (W), z_t = C s_t + d + q (Q), velocity = R s_t, with s the
rectified velocity (vx+, vx-, vy+, vy-) as in analysis/kalman.py. The KF's assumptions hold only if
z is linear in s and q is white. A KF on the plain CNN's hidden layer h decodes as well as the CNN
but its innovations are ~0.93 correlated from one 50 ms window to the next. Formulations:

  cnn        F0: the CNN (as deployed: velocity + clench heads) decoding directly
  cnn_lkf    F0: the same CNN, KF fitted afterwards on its hidden layer h (32), memory 0.2 s
             (= tools/train_latent_kalman.py)
  f1_white   F1, KF-friendly featurizer: CNN loss + linearity of z (8) in s (||z - C s - d||^2, C, d
             learned) + whiteness of the residual r = z - C s - d (squared lag-1..4 autocorrelation
             matrices of the standardized residual) + a unit-variance constraint on z; KF fitted
             afterwards on z
  f2a        F2, co-trained: from the trained CNN, a projection z (8) and a differentiable KF unrolled
             over each training crop; loss = filtered velocity MSE (+ clench), trunk, projection and
             KF parameters trained together
  f2b        f2a + the KF's Gaussian innovation log-likelihood (its noise model must match its
             innovations)
  f2c        f2b + whiteness of the normalized innovations S_t^(-1/2) e_t
  f2d        f2b with heteroscedastic observation noise: the trunk also outputs a per-window
             diagonal Q_t, so the filter can trust some windows more than others
  arch_*     architecture variants of a formulation (receptive field, latent size, state), see CONFIGS

Data (subject0, current mapping; live features as deployed: log channel ratios + level, 14 inputs,
built by analysis/eight_target.prep_open / prep_closed, cache in Data/latent_kalman/cache):
  train  open loop 2026-11-08 x2, 2026-11-17 15:08 and 16:07 (labels: planned velocity at the
         session's chosen lag; clench labels as in clench_detect)
  test   open loop 2026-11-18 18:22 and 18:56 (a new day, no recalibration), and the 2026-11-18
         closed-loop runs 18:27, 19:03, 19:16 (eight_target.score_cl8: decoded direction vs cursor-to-
         goal direction, against the decoder that ran live, which had been fine-tuned that day)
Scores: R^2 vx / vy, direction within 22.5 / 45 deg while moving, decoded speed while the label is 0
(holds, cue, clench, idle), delay of the decoded speed (cross-correlation peak), and for KF models
the whiteness of the normalized innovations (mean lag-1 and lag-4 autocorrelation; 0 if the model
fits) and the mean normalized innovation squared per dimension (1 if consistent). Mean +- SD over
seeds. Runs on the CPU (the KF recursion is many tiny steps); writes Data/latent_kalman/{preds,report}.
"""

from __future__ import annotations

import argparse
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
from analysis.decoder_quickstart import CausalConv1d, cutCrops  # noqa: E402
from analysis.kalman import fit_kalman  # noqa: E402

OUT = REPO / "Data" / "latent_kalman"
OPEN = {"ol4a": "subject0_2026-11-08_16-16-10", "ol4b": "subject0_2026-11-08_16-35-47",
        "cal4": "subject0_2026-11-17_15-08-37", "ol8": "subject0_2026-11-17_16-07-15",
        "cal8a": "subject0_2026-11-18_18-22-47", "cal8b": "subject0_2026-11-18_18-56-20"}
CLOSED = {"cl1827": "sessions/subject0_closed_loop/2026-11-18_18-27-33",
          "cl1903": "sessions/subject0_closed_loop/2026-11-18_19-03-36",
          "cl1916": "sessions/subject0_closed_loop/2026-11-18_19-16-11"}
TRAIN, TEST_OPEN, TEST_CLOSED = ["ol4a", "ol4b", "cal4", "ol8"], ["cal8a", "cal8b"], list(CLOSED)
DT, CROP, BATCH, BURN = 0.05, 128, 16, 10
EPOCHS_CNN, EPOCHS_KF = 150, 40
TAU0 = 0.2
D8 = (1, 2, 4, 8)

# name: (formulation, options)
CONFIGS = {
    "cnn": ("cnn", {}),
    "cnn_lkf": ("cnn_lkf", {}),
    "f1_white": ("f1", {"white": 1.0, "lin": 1.0}),
    "f1_lin": ("f1", {"white": 0.0, "lin": 1.0}),
    "f2a": ("f2", {"nll": 0.0, "white": 0.0}),
    "f2b": ("f2", {"nll": 0.1, "white": 0.0}),
    "f2c": ("f2", {"nll": 0.1, "white": 1.0}),
    "f2d": ("f2", {"nll": 0.1, "white": 0.0, "hetero": True}),
}
# architecture sweep (filled in once the formulations are compared): receptive field, latent size, state
for dil, tag in (((), "rf1"), ((1,), "rf3"), ((1, 2, 4), "rf15")):
    CONFIGS[f"arch_{tag}_f2b"] = ("f2", {"nll": 0.1, "white": 0.0, "dilations": dil})
    CONFIGS[f"arch_{tag}_cnn"] = ("cnn", {"dilations": dil})
    CONFIGS[f"arch_{tag}_lkf"] = ("cnn_lkf", {"dilations": dil})
for m in (4, 16, 32):
    CONFIGS[f"arch_m{m}_f2b"] = ("f2", {"nll": 0.1, "white": 0.0, "m": m})
CONFIGS["arch_vstate_f2b"] = ("f2", {"nll": 0.1, "white": 0.0, "state": "v"})


# ================================================================ data

def prep():
    et.OUT, et.OPEN, et.CLOSED = OUT, OPEN, CLOSED
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    for k in OPEN:
        if not (OUT / "cache" / f"{k}.npz").exists():
            print(et.prep_open(k), flush=True)
    for k in CLOSED:
        if not (OUT / "cache" / f"{k}.npz").exists():
            print(et.prep_closed(k), flush=True)


def load(key):
    et.OUT = OUT
    c = et._load(key)
    if key in OPEN:
        li = list(c["lag_grid"]).index(int(c["lag"]))
        c["V"] = c["Y"][li].astype(np.float64)
    return c


def train_seqs():
    """[(X (C, T), Y (2, T), mv (T,), yc (T,))] per block of the training sessions, at each session's lag."""
    out = []
    for k in TRAIN:
        c = load(k)
        out += et._openSeqs(c, int(c["lag"]))
    return out


# ================================================================ model

def rect(V):
    """(..., 2, T) or (n, 2) velocity -> rectified state (..., 4, T) / (n, 4)."""
    if V.ndim == 2 and V.shape[1] == 2:
        vx, vy = V[:, 0], V[:, 1]
        f = np if isinstance(V, np.ndarray) else torch
        return f.stack([f.clip(vx, 0, None), f.clip(-vx, 0, None), f.clip(vy, 0, None), f.clip(-vy, 0, None)], 1)
    vx, vy = V[..., 0, :], V[..., 1, :]
    return torch.stack([vx.clamp(min=0), (-vx).clamp(min=0), vy.clamp(min=0), (-vy).clamp(min=0)], -2)


READ = {"rect": torch.tensor([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]]), "v": torch.eye(2)}


class Featurizer(nn.Module):
    """Causal trunk (as clench_detect.ClenchCNN) with heads: velocity (standardized), clench logit, latent z,
    and optionally a per-window log observation variance for z."""

    def __init__(self, nIn, nHidden=32, kernel=3, dilations=D8, dropout=0.4, m=8, hetero=False):
        super().__init__()
        self.config = dict(nIn=nIn, nHidden=nHidden, kernel=kernel, dilations=list(dilations), dropout=dropout, m=m,
                           hetero=hetero)
        self.inp = nn.Conv1d(nIn, nHidden, 1)
        self.blocks = nn.ModuleList(nn.Sequential(CausalConv1d(nHidden, nHidden, kernel, d), nn.GELU(),
                                                  nn.Dropout(dropout)) for d in dilations)
        self.out = nn.Conv1d(nHidden, 3, 1)  # vx, vy, clench: same layout as ClenchCNN
        self.proj = nn.Conv1d(nHidden, m, 1)
        self.logq = nn.Conv1d(nHidden, m, 1) if hetero else None

    def trunk(self, x):
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return h

    def forward(self, x):
        h = self.trunk(x)
        return h, self.out(h), self.proj(h), (self.logq(h) if self.logq is not None else None)


class TorchKF(nn.Module):
    """Differentiable KF over (B, m, T) observations. A = a I (a learned, init from TAU0), W diagonal, Q full
    (Cholesky) or per-window diagonal; the rectified state is clipped at 0 (ReLU) after each update."""

    def __init__(self, m, state="rect", init=None):
        super().__init__()
        ms = 4 if state == "rect" else 2
        self.state, self.ms = state, ms
        a0 = np.exp(-DT / TAU0)
        self.a_logit = nn.Parameter(torch.tensor(float(np.log(a0 / (1 - a0)))))
        self.logw = nn.Parameter(torch.zeros(ms))
        self.C = nn.Parameter(torch.randn(m, ms) * 0.1)
        self.d = nn.Parameter(torch.zeros(m))
        self.Lq = nn.Parameter(torch.eye(m))
        self.logp0 = nn.Parameter(torch.zeros(ms))
        if init is not None:
            self.load_numpy(init)

    def load_numpy(self, p):
        """From analysis/kalman.fit_kalman's dict (or the same keys for the v state)."""
        with torch.no_grad():
            a = float(np.asarray(p["A"])[0, 0])
            self.a_logit.copy_(torch.tensor(np.log(a / (1 - a))))
            self.logw.copy_(torch.tensor(np.log(np.diag(np.asarray(p["W"])) + 1e-8)))
            self.C.copy_(torch.tensor(np.asarray(p["C"]), dtype=torch.float32))
            self.d.copy_(torch.tensor(np.asarray(p["d"]), dtype=torch.float32))
            self.Lq.copy_(torch.linalg.cholesky(torch.tensor(np.asarray(p["Q"]), dtype=torch.float32)
                                                + 1e-5 * torch.eye(len(p["d"]))))
            self.logp0.copy_(torch.tensor(np.log(np.diag(np.asarray(p["P0"])) + 1e-8)))

    def matrices(self):
        a = torch.sigmoid(self.a_logit)
        ms = self.ms
        L = torch.tril(self.Lq)
        return (a * torch.eye(ms), torch.diag(self.logw.exp()), L @ L.T + 1e-4 * torch.eye(len(self.d)),
                torch.diag(self.logp0.exp()))

    def forward(self, z, logq=None):
        """z (B, m, T) -> state (B, ms, T), normalized innovations (B, m, T), log det S (B, T)."""
        B, m, T = z.shape
        A, W, Q, P = self.matrices()
        C, d = self.C, self.d
        s = z.new_zeros(B, self.ms)
        P = P.expand(B, -1, -1) if logq is not None else P
        states, eps, logdet = [], [], []
        I = torch.eye(self.ms)
        for t in range(T):
            s = s @ A.T
            P = A @ P @ A.T + W
            Qt = torch.diag_embed(logq[:, :, t].exp()) + 1e-4 * torch.eye(m) if logq is not None else Q
            S = C @ P @ C.T + Qt
            L = torch.linalg.cholesky(S)
            e = z[:, :, t] - s @ C.T - d
            CP = C @ P
            if logq is None:
                K = torch.cholesky_solve(CP, L).T  # (ms, m), shared over the batch
                s = s + e @ K.T
                IKC = I - K @ C
                P = IKC @ P @ IKC.T + K @ Qt @ K.T
                eps.append(torch.linalg.solve_triangular(L, e.T, upper=False).T)
                logdet.append(2 * torch.log(torch.diagonal(L)).sum().expand(B))
            else:
                K = torch.cholesky_solve(CP, L).transpose(1, 2)  # (B, ms, m)
                s = s + (K @ e[:, :, None])[:, :, 0]
                IKC = I - K @ C
                P = IKC @ P @ IKC.transpose(1, 2) + K @ Qt @ K.transpose(1, 2)
                eps.append(torch.linalg.solve_triangular(L, e[:, :, None], upper=False)[:, :, 0])
                logdet.append(2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1))
            if self.state == "rect":
                s = torch.relu(s)
            states.append(s)
        return torch.stack(states, 2), torch.stack(eps, 2), torch.stack(logdet, 1)

    def numpy_params(self):
        A, W, Q, P0 = (x.detach().numpy().astype(np.float64) for x in self.matrices())
        return {"A": A.tolist(), "W": W.tolist(), "C": self.C.detach().numpy().astype(np.float64).tolist(),
                "d": self.d.detach().numpy().astype(np.float64).tolist(), "Q": Q.tolist(), "P0": P0.tolist(),
                "readout": READ[self.state].numpy().tolist(), "clip": list(range(4)) if self.state == "rect" else []}


def whiteness(r, mask, lags=(1, 2, 3, 4)):
    """Mean squared lag-k cross-correlation matrices (k in lags) of standardized r (B, m, T) over masked windows."""
    r = r * mask[:, None]
    n = mask.sum().clamp(min=1)
    mu = r.sum((0, 2)) / n
    r = (r - mu[None, :, None]) * mask[:, None]
    sd = ((r ** 2).sum((0, 2)) / n).sqrt() + 1e-6
    r = r / sd[None, :, None]
    out = 0.0
    for k in lags:
        both = mask[:, k:] * mask[:, :-k]
        R = torch.einsum("bit,bjt->ij", r[:, :, k:] * both[:, None], r[:, :, :-k] * both[:, None]) / both.sum().clamp(min=1)
        out = out + (R ** 2).mean()
    return out / len(lags)


# ================================================================ training

def stats(seqs):
    Xall = np.hstack([X for X, *_ in seqs])
    Yall = np.hstack([Y[:, M] for _, Y, M, _ in seqs])
    return (Xall.mean(1, keepdims=True), Xall.std(1, keepdims=True) + 1e-8, Yall.std(1, keepdims=True) + 1e-8)


def tensors(seqs, mu, sd):
    T = lambda A: torch.tensor(A, dtype=torch.float32)  # noqa: E731
    return [(T((X - mu) / sd), T(np.vstack([Y, np.maximum(c, 0)[None]])), T(np.vstack([M, c != -100])))
            for X, Y, M, c in seqs]


def batches(data, g):
    crops = cutCrops(data, CROP, g)
    for idx in torch.randperm(len(crops), generator=g).split(BATCH):
        yield (torch.stack(z) for z in zip(*(crops[i] for i in idx)))


def cnn_loss(out, Y, M, ysd, posWeight):
    mv, mc = M[:, 0] > 0, M[:, 1] > 0
    v = ((out[:, :2] - Y[:, :2] / ysd[None, :, None]) ** 2).mean(1)[mv].mean()
    bce = nn.functional.binary_cross_entropy_with_logits(out[:, 2], Y[:, 2], pos_weight=torch.tensor(posWeight),
                                                         reduction="none")[mc].mean() / posWeight if mc.any() else 0.0
    return v + bce


def scale_penalty(z, mask):
    var = ((z - z.mean((0, 2), keepdim=True)) ** 2 * mask[:, None]).sum((0, 2)) / mask.sum().clamp(min=1)
    return (torch.log(var + 1e-6) ** 2).mean()


def train_model(cfg, seed, seqs, log=print):
    form, opt = CONFIGS[cfg]
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    mu, sd, ysdN = stats(seqs)
    ysd = torch.tensor(ysdN[:, 0], dtype=torch.float32)
    data = tensors(seqs, mu, sd)
    yc = np.hstack([c for *_, c in seqs])
    posWeight = float((yc == 0).sum() / max((yc == 1).sum(), 1))
    m = opt.get("m", 8)
    net = Featurizer(len(mu), dilations=opt.get("dilations", D8), m=m, hetero=opt.get("hetero", False))
    state = opt.get("state", "rect")
    Rm = READ[state]
    lin = None
    if form == "f1":
        lin = nn.ParameterDict({"C": nn.Parameter(torch.randn(m, 4) * 0.1), "d": nn.Parameter(torch.zeros(m))})
    params = list(net.parameters()) + (list(lin.parameters()) if lin is not None else [])
    optim = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-3)
    for ep in range(EPOCHS_CNN):
        net.train()
        for X, Y, M in batches(data, g):
            h, out, z, _ = net(X)
            loss = cnn_loss(out, Y, M, ysd, posWeight)
            if form == "f1":
                mv = M[:, 0]
                r = z - torch.einsum("mk,bkt->bmt", lin["C"], rect(Y[:, :2])) - lin["d"][None, :, None]
                varz = ((z - z.mean((0, 2), keepdim=True)) ** 2).mean()
                loss = loss + opt["lin"] * ((r ** 2).mean(1) * mv).sum() / mv.sum().clamp(min=1) / (varz + 1e-6)
                if opt["white"]:
                    loss = loss + opt["white"] * whiteness(r, mv)
                loss = loss + 0.1 * scale_penalty(z, mv)
            optim.zero_grad()
            loss.backward()
            optim.step()
    net.eval()
    model = {"net": net, "mu": mu, "sd": sd, "ysd": ysdN, "form": form, "state": state, "cfg": cfg}
    if form in ("cnn_lkf", "f1", "f2"):
        # post-hoc KF on h (cnn_lkf) or z (f1, and the f2 initialization), memory TAU0, on the training windows
        Z, V = [], []
        for (X, Y, M, _), (Xt, *_rest) in zip(seqs, data):
            with torch.no_grad():
                h, _, z, _ = net(Xt[None])
            feat = h if form == "cnn_lkf" else z
            Z.append(feat[0].numpy().T[M])
            V.append(Y.T[M])
        Z, V = np.vstack(Z).astype(np.float64), np.vstack(V)
        if state == "rect":
            kfp = fit_kalman(Z, V, tau_s=TAU0, dt=DT)
        else:
            kfp = _fit_kalman_v(Z, V)
        model["kf_numpy"] = kfp
    if form == "f2":
        kf = TorchKF(m, state, init=model["kf_numpy"])
        optim = torch.optim.AdamW([{"params": net.parameters(), "lr": 3e-4},
                                   {"params": kf.parameters(), "lr": 1e-2, "weight_decay": 0.0}], weight_decay=1e-3)
        for ep in range(EPOCHS_KF):
            net.train()
            for X, Y, M in batches(data, g):
                h, out, z, logq = net(X)
                s, eps, logdet = kf(z, logq)
                v = torch.einsum("km,bmt->bkt", Rm, s)
                keep = M[:, 0].clone()
                keep[:, :BURN] = 0
                loss = (((v - Y[:, :2]) / ysd[None, :, None]) ** 2).mean(1).mul(keep).sum() / keep.sum().clamp(min=1)
                mc = M[:, 1] > 0
                if mc.any():
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(
                        out[:, 2], Y[:, 2], pos_weight=torch.tensor(posWeight), reduction="none")[mc].mean() / posWeight
                allw = torch.ones_like(keep)
                allw[:, :BURN] = 0
                if opt["nll"]:
                    nll = 0.5 * (logdet + (eps ** 2).sum(1)) / m
                    loss = loss + opt["nll"] * (nll * allw).sum() / allw.sum()
                if opt["white"]:
                    loss = loss + opt["white"] * whiteness(eps, allw)
                loss = loss + 0.1 * scale_penalty(z, allw)
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(net.parameters()) + list(kf.parameters()), 5.0)
                optim.step()
        net.eval()
        model["kf"] = kf
        model["kf_numpy"] = kf.numpy_params()
    return model


def _fit_kalman_v(Z, V):
    """fit_kalman's recipe with the plain velocity state (no rectification)."""
    X = np.column_stack([V, np.ones(len(V))])
    B = np.linalg.lstsq(X, Z, rcond=None)[0]
    R = Z - X @ B
    a = float(np.exp(-DT / TAU0))
    cov = np.cov(V.T)
    Q = R.T @ R / len(R)
    Q += 1e-6 * np.trace(Q) / len(Q) * np.eye(len(Q))
    return {"A": (a * np.eye(2)).tolist(), "W": ((1 - a * a) * cov).tolist(), "C": B[:-1].T.tolist(),
            "d": B[-1].tolist(), "Q": Q.tolist(), "P0": cov.tolist(),
            "readout": np.eye(2).tolist(), "clip": []}


# ================================================================ evaluation

def decode(model, X):
    """One causal pass over a whole session's windows X (T, C): velocity (T, 2), and for KF models the normalized
    innovations (T, m) and NIS; the KF runs on through the session, as live."""
    net = model["net"]
    x = torch.tensor(((X.T - model["mu"]) / model["sd"])[None], dtype=torch.float32)
    with torch.no_grad():
        h, out, z, logq = net(x)
    if model["form"] == "cnn":
        return out[0, :2].numpy().T * model["ysd"][:, 0], None
    feat = (h if model["form"] == "cnn_lkf" else z)[0].numpy().T.astype(np.float64)
    from biogui.modules.center_out.decoder import _KalmanFilter
    p = model["kf_numpy"]
    if logq is not None:  # heteroscedastic: per-window diagonal Q
        kf = _KalmanFilter(p)
        V, E = [], []
        q = logq[0].numpy().T.astype(np.float64)
        for zt, qt in zip(feat, q):
            kf.Q = np.diag(np.exp(qt)) + 1e-4 * np.eye(len(qt))
            V.append(kf.step(zt))
        return np.array(V), None
    kf = _KalmanFilter(p)
    V, E = [], []
    for zt in feat:
        s = kf.A @ kf.s
        P = kf.A @ kf.P @ kf.A.T + kf.W
        S = kf.C @ P @ kf.C.T + kf.Q
        E.append(np.linalg.solve(np.linalg.cholesky((S + S.T) / 2), zt - kf.C @ s - kf.d))
        V.append(kf.step(zt))
    return np.array(V), np.array(E)


def open_scores(c, V, E):
    from analysis.common import r2
    m = c["mv"].astype(bool)
    Y, P = c["V"][m], V[m]
    s = r2(Y, P)
    sp, sph = np.hypot(*Y.T), np.hypot(*P.T)
    mv = sp > 0.2 * sp.max()
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[mv, 1], P[mv, 0]) - np.arctan2(Y[mv, 1], Y[mv, 0]))))))
    lags = range(-6, 16)
    cc = [np.corrcoef(sp[:len(sp) - k] if k >= 0 else sp[-k:], sph[k:] if k >= 0 else sph[:len(sph) + k])[0, 1]
          for k in lags]
    out = {"vx": s[0], "vy": s[1], "in22": np.mean(ang < 22.5), "in45": np.mean(ang < 45),
           "still": float(np.median(sph[sp < 0.01])), "delay_ms": 50.0 * list(lags)[int(np.argmax(cc))]}
    if E is not None:
        Em = E[m]
        seg = c["trial"][m]
        ok = np.nonzero(seg[1:] == seg[:-1])[0]
        ok4 = np.nonzero(seg[4:] == seg[:-4])[0]
        out["white1"] = float(np.mean([np.corrcoef(Em[ok, i], Em[ok + 1, i])[0, 1] for i in range(Em.shape[1])]))
        out["white4"] = float(np.mean([np.corrcoef(Em[ok4, i], Em[ok4 + 4, i])[0, 1] for i in range(Em.shape[1])]))
        out["nis"] = float(np.mean(Em ** 2))
    return {k: float(v) for k, v in out.items()}


def closed_scores(c, V):
    s = et.score_cl8(c, V)
    m = c["moving"] & (c["phase"] == 3)
    u = c["to_goal"][m] / np.hypot(*c["to_goal"][m].T)[:, None]
    s["toward"] = float(np.median(np.sum(V[m] * u, 1)))
    return s


CAL_FOR = {"cal8a": ["cl1827"], "cal8b": ["cl1903", "cl1916"]}  # the day's calibration -> closed-loop runs after it


def features(model, X):
    """The model's observation for each window: h (cnn, cnn_lkf) or z (f1, f2), plus per-window log Q (f2d)."""
    x = torch.tensor(((X.T - model["mu"]) / model["sd"])[None], dtype=torch.float32)
    with torch.no_grad():
        h, out, z, logq = model["net"](x)
    f = h if model["form"] in ("cnn", "cnn_lkf") else z
    return f[0].numpy().T.astype(np.float64), (logq[0].numpy().T.astype(np.float64) if logq is not None else None)


def refit(model, F, V):
    """Recalibrate on a day's windows: the CNN's linear readout (ridge on h), or the KF's C, d, Q (A, W, P0 kept)."""
    if model["form"] == "cnn":
        from sklearn.linear_model import RidgeCV
        from analysis.common import ALPHAS
        return RidgeCV(alphas=ALPHAS).fit(F, V)
    S = rect(V) if model["state"] == "rect" else V
    X = np.column_stack([S, np.ones(len(S))])
    B = np.linalg.lstsq(X, F, rcond=None)[0]
    R = F - X @ B
    Q = R.T @ R / len(R)
    Q += 1e-6 * np.trace(Q) / len(Q) * np.eye(len(Q))
    return {**model["kf_numpy"], "C": B[:-1].T.tolist(), "d": B[-1].tolist(), "Q": Q.tolist()}


def decode_with(model, params, F, logq=None):
    if model["form"] == "cnn":
        return params.predict(F), None
    from biogui.modules.center_out.decoder import _KalmanFilter
    kf = _KalmanFilter(params)
    V, E = [], []
    for i, zt in enumerate(F):
        if logq is not None:
            kf.Q = np.diag(np.exp(logq[i])) + 1e-4 * np.eye(len(zt))
        s = kf.A @ kf.s
        P = kf.A @ kf.P @ kf.A.T + kf.W
        S = kf.C @ P @ kf.C.T + kf.Q
        E.append(np.linalg.solve(np.linalg.cholesky((S + S.T) / 2), zt - kf.C @ s - kf.d))
        V.append(kf.step(zt))
    return np.array(V), np.array(E)


def recalibrated(model, tests):
    """Scores after recalibrating on each test day's calibration: leave-one-block-out on the calibration itself,
    and the closed-loop runs after it (fitted on the whole calibration)."""
    res = {}
    for cal, closed in CAL_FOR.items():
        c = tests[cal]
        F, logq = features(model, c["X"].astype(np.float64))
        m = c["mv"].astype(bool)
        seg = c["seg"]
        P = np.zeros((len(F), 2))
        E = np.zeros_like(F) if model["form"] != "cnn" else None
        for b in np.unique(seg):
            tr, te = m & (seg != b), seg == b
            p = refit(model, F[tr], c["V"][tr])
            Pb, Eb = decode_with(model, p, F[te], logq[te] if logq is not None else None)
            P[te] = Pb
            if E is not None:
                E[te] = Eb
        res[f"{cal}_recal"] = open_scores(c, P, E)
        p = refit(model, F[m], c["V"][m])
        for k in closed:
            Fk, lq = features(model, tests[k]["X"].astype(np.float64))
            res[f"{k}_recal"] = closed_scores(tests[k], decode_with(model, p, Fk, lq)[0])
    return res


def run(args):
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("LKF_THREADS", 4)))
    seqs = train_seqs()
    tests = {k: load(k) for k in TEST_OPEN + TEST_CLOSED}
    for cfg in args.configs:
        for seed in args.seeds:
            path = OUT / "preds" / f"{cfg}__s{seed}.json"
            if path.exists() and not args.force:
                continue
            t0 = time.time()
            model = train_model(cfg, seed, seqs)
            res = {"cfg": cfg, "seed": seed, "train_s": time.time() - t0}
            for k, c in tests.items():
                V, E = decode(model, c["X"].astype(np.float64))
                res[k] = open_scores(c, V, E) if k in TEST_OPEN else closed_scores(c, V)
            res.update(recalibrated(model, tests))
            if "kf_numpy" in model:
                res["kf_tau_s"] = float(-DT / np.log(np.asarray(model["kf_numpy"]["A"])[0, 0]))
            path.write_text(json.dumps(res, indent=1))
            print(f"{cfg} seed {seed}: {res['train_s']:.0f} s; " + "; ".join(
                f"{k} vx {res[k]['vx']:.2f} vy {res[k]['vy']:.2f} ±45 {res[k]['in45']:.0%}"
                + (f" white {res[k]['white1']:.2f}" if 'white1' in res[k] else "") for k in TEST_OPEN) + "; " + "; ".join(
                f"{k} ±45 {res[k]['cl_in45']:.0%}" for k in TEST_CLOSED), flush=True)
            if args.save and cfg in args.save:
                torch.save(model_state(model), OUT / "preds" / f"{cfg}__s{seed}.pt")


def model_state(model):
    """Everything needed to rebuild the model (for export to a live checkpoint)."""
    return {"state_dict": model["net"].state_dict(), "config": model["net"].config, "mu": model["mu"],
            "sd": model["sd"], "ysd": model["ysd"], "form": model["form"], "state": model["state"],
            "kf": model.get("kf_numpy"), "cfg": model["cfg"]}


def report(args):
    rows = {}
    for p in sorted((OUT / "preds").glob("*.json")):
        r = json.loads(p.read_text())
        rows.setdefault(r["cfg"], []).append(r)

    def agg(rs, k, f):
        vals = [x[k][f] for x in rs if f in x.get(k, {})]
        return (np.mean(vals), np.std(vals)) if vals else (np.nan, np.nan)

    lines = ["# Latent Kalman decoders: featurizer + Kalman filter", "",
             "_Generated by `python analysis/latent_kalman.py report`; see the module docstring for the formulations "
             "and protocol. Trained on subject0 2026-11-08 x2 and 2026-11-17 (open loop), tested on 2026-11-18 "
             "(a new day); means over seeds (see the `seeds` column)._", ""]
    lines += ["## Open loop, 2026-11-18 calibrations (18:22 | 18:56)", "",
              "| config | seeds | vx R² | vy R² | ±22.5° | ±45° | speed when still | delay ms | innov. ac lag 1 | lag 4 | NIS/dim |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cfg, rs in rows.items():
        cells = []
        for f, fmt in (("vx", "{:.2f}"), ("vy", "{:.2f}"), ("in22", "{:.0%}"), ("in45", "{:.0%}"), ("still", "{:.3f}"),
                       ("delay_ms", "{:.0f}"), ("white1", "{:.2f}"), ("white4", "{:.2f}"), ("nis", "{:.2f}")):
            a, b = agg(rs, "cal8a", f), agg(rs, "cal8b", f)
            cells.append("—" if np.isnan(a[0]) else f"{fmt.format(a[0])} \\| {fmt.format(b[0])}")
        lines.append(f"| {cfg} | {len(rs)} | " + " | ".join(cells) + " |")
    lines += ["", "## Closed loop, 2026-11-18 (offline decode of the recorded EMG; 18:27 | 19:03 | 19:16)", "",
              "| config | ±22.5° | ±45° | reach ±45° | back ±45° | trials ok | toward goal |", "|---|---|---|---|---|---|---|"]
    for cfg, rs in rows.items():
        cells = []
        for f, fmt in (("cl_in22", "{:.0%}"), ("cl_in45", "{:.0%}"), ("cl_reach_in45", "{:.0%}"),
                       ("cl_back_in45", "{:.0%}"), ("cl_trials_ok", "{:.0%}"), ("toward", "{:.3f}")):
            cells.append(" \\| ".join(fmt.format(agg(rs, k, f)[0]) for k in TEST_CLOSED))
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
    lines += ["", "## Recalibrated on the day's calibration (CNN: its linear readout refitted; KF models: C, d, Q "
              "refitted, featurizer and dynamics kept)", "",
              "Open loop: leave-one-block-out within the calibration (18:22 \\| 18:56). Closed loop: fitted on the "
              "whole calibration, decoding the runs after it (18:27 \\| 19:03 \\| 19:16).", "",
              "| config | vx R² | vy R² | ±45° | speed when still | innov. ac lag 1 | NIS/dim | closed ±22.5° | closed ±45° | trials ok |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for cfg, rs in rows.items():
        cells = []
        for f, fmt in (("vx", "{:.2f}"), ("vy", "{:.2f}"), ("in45", "{:.0%}"), ("still", "{:.3f}"), ("white1", "{:.2f}"),
                       ("nis", "{:.2f}")):
            a, b = agg(rs, "cal8a_recal", f), agg(rs, "cal8b_recal", f)
            cells.append("—" if np.isnan(a[0]) else f"{fmt.format(a[0])} \\| {fmt.format(b[0])}")
        for f, fmt in (("cl_in22", "{:.0%}"), ("cl_in45", "{:.0%}"), ("cl_trials_ok", "{:.0%}")):
            cells.append(" \\| ".join(fmt.format(agg(rs, f"{k}_recal", f)[0]) for k in TEST_CLOSED))
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
    live = []
    for k in TEST_CLOSED:
        c = load(k)
        live.append(closed_scores(c, c["vdec"]))
    lines.append("| live decoder (logged, fine-tuned that day) | " + " | ".join(
        " \\| ".join(fmt.format(x[f]) for x in live) for f, fmt in (
            ("cl_in22", "{:.0%}"), ("cl_in45", "{:.0%}"), ("cl_reach_in45", "{:.0%}"), ("cl_back_in45", "{:.0%}"),
            ("cl_trials_ok", "{:.0%}"), ("toward", "{:.3f}"))) + " |")
    out = REPO / "analysis" / "LATENT_KALMAN_RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "run", "report"])
    ap.add_argument("--configs", nargs="*", default=["cnn", "cnn_lkf", "f1_lin", "f1_white", "f2a", "f2b", "f2c", "f2d"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--save", nargs="*", default=[], help="configs whose trained models to keep (.pt) for export")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"prep": lambda a: prep(), "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
