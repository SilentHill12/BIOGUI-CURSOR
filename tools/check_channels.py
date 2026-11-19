"""
Flag bad EMG channels in an aligned session, and compare with the channels a model uses.

    python tools/check_channels.py Data/aligned/<subject>_<stamp>_aligned.npz [--model models/<model>.pt]

Per channel (0-15, as recorded): the median over 200 ms windows of the RMS of the 20 Hz
high-passed signal, relative to the median channel. Flags:
- flat: below 5% of the median (dead or disconnected; channel 6 on the first headsets);
- unresponsive: its loudest 5% of windows barely louder than its typical level, i.e. it
  never picks up muscle activity (channel 7 on the first headsets: noise floor only);
- duplicate: correlation above 0.999 with a lower-numbered channel (shorted; on the first
  headsets, 2 duplicates 1).
With --model, also says whether the flagged channels are exactly the ones the model drops.
Exit code 1 if they are not, so a script can stop before fine-tuning on a bad channel.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

FLAT = 0.05
UNRESPONSIVE = 1.15  # subject2 2026-11-09: channel 7 at 1.07, working channels 1.30 and up
DUPLICATE = 0.999


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("aligned")
    p.add_argument("--model", help="CNN checkpoint (.pt) whose dropped channels to compare with")
    args = p.parse_args()

    d = np.load(args.aligned)
    import json

    fs = float(json.loads(str(d["meta"]))["fs_estimated"])
    emg = d["emg"][d["kind"] > 0].astype(np.float64)
    x = sosfiltfilt(butter(4, 20, "highpass", fs=fs, output="sos"), emg - emg.mean(0), axis=0)
    # median over 200 ms windows, not the overall RMS: a channel that is flat with rare jumps
    # (channel 6 on the first headsets) would otherwise look loud
    n = int(0.2 * fs)
    win = x[: len(x) // n * n].reshape(-1, n, x.shape[1])
    wrms = np.sqrt((win**2).mean(1))
    rms = np.median(wrms, axis=0)
    rel = rms / np.median(rms)
    activity = np.percentile(wrms, 95, axis=0) / np.maximum(rms, 1e-12)  # loud windows vs typical ones
    sd = x.std(0)
    corr = np.corrcoef(np.where(sd > 0, x, np.random.default_rng(0).normal(size=x.shape)).T)  # constant channels: noise
    flagged = {}
    for c in range(len(rms)):
        if rel[c] < FLAT:
            flagged[c] = f"flat ({100 * rel[c]:.1f}% of the median channel)"
        elif activity[c] < UNRESPONSIVE:
            flagged[c] = f"unresponsive (loudest 5% of windows only {activity[c]:.2f}x its typical level)"
        else:
            dup = [k for k in range(c) if abs(corr[c, k]) > DUPLICATE]
            if dup:
                flagged[c] = f"duplicate of channel {dup[0]} (r = {corr[c, dup[0]]:.5f})"
    print("channel  RMS rel. to median  " + "  ".join(f"{c:>4d}" for c in range(len(rms))))
    print("                             " + "  ".join(f"{r:4.2f}" for r in rel))
    for c, why in flagged.items():
        print(f"  channel {c}: {why}")
    if not flagged:
        print("  no flat or duplicate channels")
    bad = sorted(flagged)
    print(f"bad channels: {bad}")

    if args.model:
        import torch

        ck = torch.load(args.model, map_location="cpu", weights_only=True)
        drop = sorted(ck["features"]["drop_channels"])
        if bad == drop:
            print(f"OK: the model drops exactly these ({drop})")
        else:
            print(f"MISMATCH: the model drops {drop} but this recording's bad channels are {bad}. "
                  "Do not fine-tune; ask what to do.")
            sys.exit(1)


if __name__ == "__main__":
    main()
