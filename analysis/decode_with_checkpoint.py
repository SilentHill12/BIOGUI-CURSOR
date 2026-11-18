"""
Decode a session with a saved CNN checkpoint (analysis/decoder_quickstart.py --save-model)
and score it against the planned cursor velocity.

    python analysis/decode_with_checkpoint.py models/cnn_subject0_2026-10-29_14-51-18.pt Data/aligned/<subject>_<stamp>_aligned.npz

The features are rebuilt with the settings stored in the checkpoint (channels dropped,
200 ms causal RMS every 50 ms, running level, log), normalized with the checkpoint's
training statistics, and run through the CNN in one causal pass over the whole session.
Prints R^2 for vx and vy on trial windows (blocks 2-8 unless --include-block1). On the
session the checkpoint was trained on, these windows are training data, so the score
only checks that loading works; the cross-validated scores are in ckpt["training"].

In your own code:

    from analysis.decoder_quickstart import loadCnn
    model, ckpt = loadCnn("models/cnn_subject0_2026-10-29_14-51-18.pt")
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.causal_check import running_level, velocity  # noqa: E402
from analysis.common import r2  # noqa: E402
from analysis.decoder_quickstart import loadCnn, logInputs  # noqa: E402
from analysis.features import KIND_TRIAL, compute_envelopes  # noqa: E402


def decodeSession(model, ckpt, aligned):
    """Decoded (vx, vy) at every 50 ms window of the session, (nWin, 2), and the envelopes."""
    f = ckpt["features"]
    env = compute_envelopes(aligned, f["drop_channels"], win_s=f["win_s"], step_s=f["step_s"], causal=f["causal"],
                            highpass_hz=f.get("highpass_hz", 20.0), n_harmonics=f.get("n_harmonics", 8),
                            lowpass_hz=f.get("lowpass_hz"))
    if env.channels != f["channels"]:
        raise ValueError(f"channels {env.channels} differ from the checkpoint's {f['channels']}")
    X = logInputs(env, f.get("ratios", False), f["running_level_tau_s"], f.get("level_input", False))
    x = (torch.tensor(X.T, dtype=torch.float32) - ckpt["mu"][:, None]) / ckpt["sd"][:, None]
    with torch.no_grad():
        v = model(x[None].to(next(model.parameters()).device))[0].cpu()
    return (v.T * ckpt["ysd"] + ckpt["ymu"]).numpy(), env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("aligned")
    p.add_argument("--include-block1", action="store_true")
    args = p.parse_args()

    model, ckpt = loadCnn(args.checkpoint)
    V, env = decodeSession(model, ckpt, args.aligned)
    m = (env.kind == KIND_TRIAL) & (args.include_block1 | (env.block != 0)) & ~env.dropped
    Y = velocity(env, ckpt["labels"]["lag_ms"] / 1000)[m][:, :2]
    s = r2(Y, V[m])
    t = ckpt["training"]
    print(f"checkpoint trained on {t['session']} blocks {t['blocks']} (commit {t['git_commit']}); "
          f"cross-validated R^2 vx {t['cv_scores']['raw']['vx']:.3f} vy {t['cv_scores']['raw']['vy']:.3f}")
    print(f"decoded {Path(args.aligned).name}: {len(V)} windows; R^2 on trial windows vx {s[0]:.3f} vy {s[1]:.3f}")


if __name__ == "__main__":
    main()
