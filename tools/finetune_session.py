"""
Fine-tune a CNN decoder on a short calibration session recorded the same day, then point
the subject's closed-loop config at the result.

    python tools/finetune_session.py <calibration cursor_session_<stamp>.json> --subject subject0 \
        --from models/cnn_subject0_2026-11-08_two_sessions.pt --config configs/center_out_closed_loop_subject0.json

The calibration is an open-loop (scripted) session, e.g. configs/center_out_4_calibration.json
(16 trials, about 3 minutes), with the same tongue mapping as the model. Steps:
1. keep it in sessions/<subject>/<stamp> (as tools/keep_session.py; skipped if a kept
   session folder is given instead of the session file) and align it (tools/align_session.py);
2. check, on the GPU if there is one: for each block of 8 trials, fine-tune on the
   other block(s) and score this one, next to the model as is and with re-standardized
   inputs only. Printed, not used for any choice;
3. fine-tune on all trial windows and save models/<model>_ft_<stamp>.pt;
4. set the decoder path in --config (only that line changes), unless --no-config. A config that
   holds the level fixed (has "decoder.fixedLevel") also gets this calibration's level
   (tools/calibration_level.py), and so does an --also config; a latent Kalman filter is then
   fitted with that level too.

Fine-tuning re-standardizes the inputs with the calibration's per-channel mean and SD
and trains all weights (analysis/decoder_quickstart.finetuneCnn), with the model's own
features (filters, channel ratios). Epochs scale as 1/blocks: 300 for 1 block, 150 for 2.

A clench model (analysis/clench_detect.py --save-model, it has a "clench" entry) is
fine-tuned with analysis/clench_detect.finetuneClenchCnn instead: velocity and clench
together, inputs re-standardized as the model was trained (one mean and SD over all
channels, or per input for a --level-ratios model), clench labelled from the calibration's EMG bursts; the calibration must
have the clench phase. The check then also prints clicks ("clicks <model> hits/clenches
false/min") with the model's click settings, which the new model keeps.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from analysis.causal_check import velocity  # noqa: E402
from analysis.decoder_quickstart import CNN, FINETUNE_LR, SEED, blockSequences, finetuneCnn, logInputs, pickDevice  # noqa: E402
from analysis.features import KIND_TRIAL, compute_envelopes  # noqa: E402,F401
from analysis.live_envelopes import checkpoint_envelopes  # noqa: E402
from biogui.modules.center_out.schedule import IDLE_TARGET, targetPosition  # noqa: E402

EPOCHS_PER_6_BLOCKS = 50  # fine-tuning epochs at 6 blocks; scaled 6/n so the steps stay about constant
CROP = 128
_SESSION_RE = re.compile(r"cursor_session_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.json$")


def run(args: list[str]) -> None:
    print("$", " ".join(Path(a).name if os.path.isabs(a) else a for a in args[1:]), flush=True)
    subprocess.run(args, check=True, cwd=REPO)


def waitForBio(jsonPath: str, stamp: str, timeout_s: float = 30.0) -> None:
    """
    Wait until each recording's .bio exists and has stopped growing. BIOGUI writes it when
    streaming stops, so a fine-tune started right after the stop may otherwise be early.
    """
    from keep_session import STAMP_FORMAT, bioSamples, findBio

    start = datetime.datetime.strptime(stamp, STAMP_FORMAT)
    recordings = json.loads(Path(jsonPath).read_text(encoding="utf-8")).get("recordings", {})
    deadline = time.monotonic() + timeout_s
    for base in recordings.values():
        size = -1
        while True:
            bio = findBio(base, start)
            now = os.path.getsize(bio) if bio else -1
            if bio and now == size and bioSamples(bio) > 0:
                break
            if time.monotonic() > deadline:
                sys.exit(f"no complete .bio for {base} after {timeout_s:.0f} s (was streaming stopped?)")
            size = now
            time.sleep(1.0)


def keepAndAlign(source: str, subject: str) -> tuple[str, str]:
    """(kept folder, aligned .npz). source: a cursor_session_<stamp>.json or a kept folder."""
    if os.path.isdir(source):
        folder = os.path.abspath(source)
    else:
        m = _SESSION_RE.search(os.path.basename(source))
        if m is None:
            sys.exit(f"{source} is neither a kept session folder nor a cursor_session_<stamp>.json")
        folder = str(REPO / "sessions" / subject / m.group(1))
        if os.path.isdir(folder):
            print(f"already kept: {folder}")
        else:
            waitForBio(source, m.group(1))
            run([sys.executable, str(REPO / "tools" / "keep_session.py"), os.path.abspath(source), "--subject", subject])
    stamp = Path(folder).name
    aligned = REPO / "Data" / "aligned" / f"{Path(folder).parent.name}_{stamp}_aligned.npz"
    if not aligned.exists():
        run([sys.executable, str(REPO / "tools" / "align_session.py"), folder])
    return folder, str(aligned)


def cone(Y, P, deg):
    cos = np.sum(Y * P, axis=1) / (np.hypot(*Y.T) * np.hypot(*P.T) + 1e-12)
    return 100 * float(np.mean(cos > np.cos(np.deg2rad(deg))))


def score(Y, P, phase, trial, target, nTargets):
    """Direction of moving windows within ±45° / ±22.5°, and reach trials whose mean points at the nearest right target."""
    sp = np.hypot(*Y.T)
    mv = sp > 0.2 * sp.max()
    dirs = {k: np.array(targetPosition(k, nTargets, 1.0)) for k in range(1, nTargets + 1)}
    ok = n = 0
    for k in np.unique(trial[(phase == 3) & (target != IDLE_TARGET)]):
        s = (trial == k) & (phase == 3)
        mean = P[s].mean(0)
        ok += max(dirs, key=lambda d: float(np.dot(mean, dirs[d]))) == int(target[s][0])
        n += 1
    return cone(Y[mv], P[mv], 45), cone(Y[mv], P[mv], 22.5), (100 * ok / n if n else float("nan"))


def printDropped(env) -> None:
    """Report the phases left out for headset gaps (features.compute_envelopes' max_phase_drop)."""
    if env.dropped.any():
        trials = sorted({int(x) for x in env.trial[env.dropped & (env.trial > 0)]})
        print(f"headset gaps: {env.dropped.sum() * env.step_s:.1f} s of phases with over 10% of samples missing, "
              f"left out of training and scoring (trials {trials})")


def setConfigModel(configPath: str, modelPath: str) -> str:
    """Replace the decoder path in a closed-loop config, leaving the rest of the file as written. Returns the old path."""
    with open(configPath, encoding="utf-8", newline="") as fh:  # newline="": keep the file's line endings
        text = fh.read()
    pattern = re.compile(r'("decoder"\s*:\s*\{[^{}]*?"path"\s*:\s*")([^"]*)(")')
    m = pattern.search(text)
    if m is None:
        sys.exit(f"no decoder path found in {configPath}")
    with open(configPath, "w", encoding="utf-8", newline="") as fh:
        fh.write(text[: m.start(2)] + Path(modelPath).as_posix() + text[m.end(2) :])
    return m.group(2)


def finetuneClench(args, ck, folder, aligned, nTargets, device):
    """
    A clench CNN (analysis/clench_detect.py --save-model): velocity and the clench output are
    fine-tuned together, inputs re-standardized with one mean and SD over all channels (as the
    model was trained), clench labelled from the calibration's EMG bursts. The check also scores
    clicks with the model's own click settings. Returns what main() saves.
    """
    from analysis.clench_detect import (clenchSequences, finetuneClenchCnn, loadClenchModel, pooledScores,
                                        inputStats, predictClench)

    f = ck["features"]
    d = clenchSequences(aligned, f["drop_channels"], ck["labels"]["lag_ms"], f)
    env, seqs, blocks, mv, seg, bursts = (d[k] for k in ("env", "seqs", "blocks", "mv", "seg", "bursts"))
    if env.channels != f["channels"]:
        sys.exit(f"channels {env.channels} differ from the model's {f['channels']}")
    if not bursts:
        sys.exit("the calibration has no clench phase: record it with phases_ms.clench "
                 "(e.g. configs/center_out_4_calibration_subject2.json)")
    nTrials = len(np.unique(env.trial[mv]))
    printDropped(env)
    epochs = args.epochs or EPOCHS_PER_6_BLOCKS * 6 // len(blocks)
    thr, hold_ms = ck["clench"]["threshold"], ck["clench"]["hold_ms"]
    holdN = int(round(hold_ms / 1000 / env.step_s))
    print(f"calibration {Path(folder).parent.name}/{Path(folder).name}: {nTrials} trials, {len(bursts)} clenches in "
          f"{len(blocks)} block(s) of 8; clench model {Path(args.base).name}; device {device}")

    check = {}
    if not args.no_check and len(blocks) > 1:
        Y, B = d["Yv"][mv], seg[mv]
        info = (env.phase[mv], env.trial[mv], env.target[mv], nTargets)
        names = ("as is", "re-standardized", "fine-tuned")
        P = {k: np.full(Y.shape, np.nan) for k in names}
        prob = {k: np.full(len(env.t_task), np.nan) for k in names}
        ymu, ysd = ck["ymu"].numpy()[:, None], ck["ysd"].numpy()[:, None]
        base = loadClenchModel(ck)
        for b in blocks:
            train = [seqs[x] for x in blocks if x != b]
            for name, (mu_, sd_) in (("as is", (ck["mu"].numpy()[:, None], ck["sd"].numpy()[:, None])),
                                     ("re-standardized", inputStats(train, f.get("shared_norm", True)))):
                [(v, pc)] = predictClench(base, [seqs[b]], mu_, sd_, ymu, ysd)
                P[name][B == b], prob[name][seg == b] = v, pc
            [(v, pc)], _ = finetuneClenchCnn(ck, train, [seqs[b]], EPOCHS_PER_6_BLOCKS * 6 // len(train), CROP,
                                             device)
            P["fine-tuned"][B == b], prob["fine-tuned"][seg == b] = v, pc
        print("check, each block scored by a model fine-tuned on the other(s):")
        print(f"  {'':16s} {'±45°':>6s} {'±22.5°':>7s} {'reach trials':>13s}")
        for name in names:
            d45, d22, tr = score(Y, P[name], *info)
            check[name] = {"dir45": d45, "dir22": d22, "reach_trials": tr}
            print(f"  {name:16s} {d45:5.0f}% {d22:6.0f}% {tr:12.0f}%")
        print(f"clicks, same models (threshold {thr}, hold {hold_ms:g} ms): clenches clicked, false clicks per minute")
        scored = np.where(env.dropped, -1, seg)  # no clicks scored in dropped phases
        for name in names:
            r = pooledScores(env, scored, blocks, prob[name], bursts, thr, holdN)
            check[name].update(click_hits=r["hits"], clenches=r["bursts"], false_per_min=float(r["false_per_min"]))
            print(f"  clicks {name:16s} {r['hits']:3d}/{r['bursts']:<3d} {r['false_per_min']:5.2f}/min")

    _, (model, stats) = finetuneClenchCnn(ck, [seqs[b] for b in blocks], [], epochs, CROP, device)
    return model, stats, env, nTrials, epochs, check


def finetuneVelocity(args, ck, folder, aligned, nTargets, device):
    """The original path: a velocity CNN (decoder_quickstart.py --save-model). Returns what main() saves."""
    f = ck["features"]
    env = checkpoint_envelopes(aligned, f)
    if env.channels != f["channels"]:
        sys.exit(f"channels {env.channels} differ from the model's {f['channels']}")
    L = logInputs(env, f.get("ratios", False), f["running_level_tau_s"], f.get("level_input", False))
    Yfull = velocity(env, ck["labels"]["lag_ms"] / 1000)[:, :2]
    m = (env.kind == KIND_TRIAL) & ~env.dropped  # every block: a calibration is short, so block 1 is used too
    seqs = blockSequences(env, L, Yfull, m)
    blocks = sorted(seqs)
    nTrials = len(np.unique(env.trial[m]))
    printDropped(env)
    epochs = args.epochs or EPOCHS_PER_6_BLOCKS * 6 // len(blocks)
    print(f"calibration {Path(folder).parent.name}/{Path(folder).name}: {nTrials} trials in {len(blocks)} block(s) of 8; "
          f"model {Path(args.base).name}; device {device}")

    check = {}
    if not args.no_check and len(blocks) > 1:
        Y, B = Yfull[m], env.block[m]
        info = (env.phase[m], env.trial[m], env.target[m], nTargets)
        P = {k: np.full(Y.shape, np.nan) for k in ("as is", "re-standardized", "fine-tuned")}
        for b in blocks:
            train = [seqs[x] for x in blocks if x != b]
            others = np.hstack([X for X, _, _ in train])
            mu, sd = others.mean(1, keepdims=True), others.std(1, keepdims=True) + 1e-8
            X, _, M = seqs[b]
            for name, (mu_, sd_) in (("as is", (ck["mu"].numpy()[:, None], ck["sd"].numpy()[:, None])),
                                     ("re-standardized", (mu, sd))):
                model = CNN(**ck["cnn_config"])
                model.load_state_dict(ck["state_dict"])
                with torch.no_grad():
                    out = model.eval()(torch.tensor((X - mu_) / sd_, dtype=torch.float32)[None])[0].numpy()[:, M].T
                P[name][B == b] = out * ck["ysd"].numpy() + ck["ymu"].numpy()
            P["fine-tuned"][B == b] = finetuneCnn(ck, train, [seqs[b]], EPOCHS_PER_6_BLOCKS * 6 // len(train), CROP,
                                                  device)[0][0]
        print("check, each block scored by a model fine-tuned on the other(s):")
        print(f"  {'':16s} {'±45°':>6s} {'±22.5°':>7s} {'reach trials':>13s}")
        for name, pr in P.items():
            d45, d22, tr = score(Y, pr, *info)
            check[name] = {"dir45": d45, "dir22": d22, "reach_trials": tr}
            print(f"  {name:16s} {d45:5.0f}% {d22:6.0f}% {tr:12.0f}%")

    _, (model, stats) = finetuneCnn(ck, [seqs[b] for b in blocks], [], epochs, CROP, device)
    return model, stats, env, nTrials, epochs, check


def sessionFolder(name: str) -> Path:
    """'subject0_2026-11-08_16-16-10' (a decoder file's trained_on.sessions) -> sessions/subject0/2026-11-08_16-16-10."""
    return REPO / "sessions" / name[:-20] / name[-19:]


def setConfigChecked(configPath: str, modelPath: str) -> None:
    """setConfigModel, then load the config and its decoder; restore the old path if either fails."""
    from biogui.modules.center_out.config import loadCenterOutConfig
    from biogui.modules.center_out.decoder import loadDecoder

    old = setConfigModel(configPath, modelPath)
    cfg, err = loadCenterOutConfig(configPath)
    try:
        if err:
            raise ValueError(err)
        path = cfg["decoder"]["path"]
        loadDecoder(path if os.path.isabs(path) else str(REPO / path))
    except ValueError as e:
        setConfigModel(configPath, old)
        sys.exit(f"{configPath} with {modelPath} does not load ({e}); restored {old}")


def hasFixedLevel(configPath: str) -> bool:
    """True if the closed-loop config holds the level fixed (has decoder.fixedLevel)."""
    path = REPO / configPath if not os.path.isabs(configPath) else Path(configPath)
    return "fixedLevel" in json.loads(path.read_text(encoding="utf-8-sig")).get("decoder", {})


def recalibrateOther(kind: str, base: str, cnn: str, folder: str, stamp: str, fixedLevel: float | None = None) -> str:
    """
    Recalibrate a non-CNN decoder on the calibration; returns the new file (relative to the repository).
    latent_kalman: Kalman filter on the fine-tuned CNN's hidden layer (tools/train_latent_kalman.py), with the
    level held at `fixedLevel` if given.
    linear / kalman: the decoder retrained on its own training sessions plus the calibration, with its
    own choices (ridge features, Kalman memory), no cross-validation (tools/train_linear_decoders.py).
    """
    if kind == "latent_kalman":
        out = (REPO / cnn).with_name(Path(cnn).stem + "_lkf.pt")
        cmd = [sys.executable, str(REPO / "tools" / "train_latent_kalman.py"), str(REPO / cnn), folder, "--out", str(out)]
        if fixedLevel is not None:
            cmd += ["--fixed-level", f"{fixedLevel:.6g}"]
        run(cmd)
        return out.relative_to(REPO).as_posix() if out.resolve().is_relative_to(REPO) else out.as_posix()
    bundle = json.loads((REPO / base if not os.path.isabs(base) else Path(base)).read_text(encoding="utf-8"))
    t = bundle["trained_on"]
    folders = [sessionFolder(n) for n in t["sessions"]]
    if Path(folder).resolve() not in [f.resolve() for f in folders]:
        folders.append(Path(folder))
    name = f"{Path(folder).parent.name}_{stamp}"
    feat = "log" if bundle["features"].get("log_inputs") else "lin"
    cmd = [sys.executable, str(REPO / "tools" / "train_linear_decoders.py"), *map(str, folders), "--name", name,
           "--no-cv", "--drop-channels", *map(str, t.get("drop_channels", [2, 6, 7]))]
    cmd += ["--ridge-features", feat] if kind == "linear" else ["--tau", str(bundle.get("tau_s", 0.1))]
    run(cmd)
    return (Path("decoders") / f"{kind}_{name}.json").as_posix()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="calibration cursor_session_<stamp>.json, or its kept folder sessions/<subject>/<stamp>")
    p.add_argument("--subject", required=True, help="subject folder name in sessions/ (e.g. subject0)")
    p.add_argument("--from", dest="base", required=True, help="CNN checkpoint (.pt) to fine-tune")
    p.add_argument("--config", help="closed-loop config whose decoder path to set to the new model")
    p.add_argument("--no-config", action="store_true", help="do not change any config")
    p.add_argument("--out", help="output checkpoint (default models/<model>_ft_<stamp>.pt)")
    p.add_argument("--epochs", type=int, help="fine-tuning epochs on all blocks (default 300 / number of blocks)")
    p.add_argument("--no-check", action="store_true", help="skip the block-by-block check")
    p.add_argument("--also", nargs=3, action="append", default=[], metavar=("KIND", "FROM", "CONFIG"),
                   help="also recalibrate another decoder on the calibration and point CONFIG at it: KIND latent_kalman "
                        "(Kalman filter on the fine-tuned CNN, FROM ignored), or linear / kalman (retrained on the FROM "
                        "decoder file's sessions plus the calibration); repeatable")
    args = p.parse_args()
    if not args.config and not args.no_config:
        p.error("give --config to update, or --no-config")

    folder, aligned = keepAndAlign(args.session, args.subject)
    session = json.loads(next(Path(folder).glob("*_cursor_session_*.json")).read_text(encoding="utf-8"))
    if session["config"]["source"] != "scripted":
        sys.exit("the calibration must be an open-loop (scripted) session")
    nTargets = session["config"]["nTargets"]

    device = pickDevice()
    if device.type != "cuda":
        print(f"WARNING: no CUDA GPU found, fine-tuning on {device} (slower)")
    ck = torch.load(REPO / args.base if not os.path.isabs(args.base) else args.base, map_location="cpu", weights_only=True)
    f = ck["features"]
    finetune = finetuneClench if "clench" in ck else finetuneVelocity
    model, stats, env, nTrials, epochs, check = finetune(args, ck, folder, aligned, nTargets, device)
    stamp = Path(folder).name
    out = Path(args.out) if args.out else REPO / "models" / f"{Path(args.base).stem}_ft_{stamp}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    commit = os.popen(f"git -C {REPO} rev-parse --short HEAD").read().strip()
    torch.save({
        **{k: v for k, v in ck.items() if k not in ("state_dict", "mu", "sd", "ymu", "ysd", "training")},
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        **{k: torch.tensor(v, dtype=torch.float32) for k, v in stats.items()},
        "features": {**f, "start_scale": env.scale, "fs": env.fs},
        "training": {"finetuned_from": Path(args.base).name, "base_training": ck.get("training"),
                     "calibration": f"{Path(folder).parent.name}/{stamp}", "trials": nTrials, "epochs": epochs,
                     "lr": FINETUNE_LR, "crop": CROP, "seed": SEED, "git_commit": commit, "check": check},
    }, out)
    out = out.resolve()
    rel = out.relative_to(REPO).as_posix() if out.is_relative_to(REPO) else out.as_posix()
    print(f"saved {rel} (fine-tuned {epochs} epochs on {nTrials} trials)")

    # Configs that hold the level fixed ("decoder.fixedLevel") get this calibration's level
    level = None
    if any(c and hasFixedLevel(c) for c in [args.config] + [a[2] for a in args.also]):
        from calibration_level import calibrationLevel
        level, series = calibrationLevel(folder, str(out))
        print(f"fixed level {level:.6g} (calibration trial windows 10-90%: "
              f"{np.percentile(series, 10):.4g}-{np.percentile(series, 90):.4g})", flush=True)

    if args.config:
        old = setConfigModel(args.config, rel)
        from biogui.modules.center_out.config import loadCenterOutConfig
        from biogui.modules.center_out.decoder import loadDecoder
        cfg, err = loadCenterOutConfig(args.config)
        if err:
            setConfigModel(args.config, old)
            sys.exit(f"the updated config does not validate ({err}); restored {old}")
        path = cfg["decoder"]["path"]
        loadDecoder(path if os.path.isabs(path) else str(REPO / path))
        print(f"{args.config}: decoder {old} -> {rel}")
        if level is not None and hasFixedLevel(args.config):
            from calibration_level import setFixedLevel
            setFixedLevel(args.config, level)
            print(f"{args.config}: decoder.fixedLevel -> {level:.6g}", flush=True)

    for kind, base, config in args.also:
        fixed = level if hasFixedLevel(config) else None
        new = recalibrateOther(kind, base, rel, folder, stamp, fixed)
        if fixed is not None:
            from calibration_level import setFixedLevel
            setFixedLevel(config, fixed)
        setConfigChecked(config, new)
        print(f"also saved {new} ({kind}) -> {config}", flush=True)


if __name__ == "__main__":
    main()
