"""
Segment an aligned center-out session by trial, then by phase.

    python tools/segment_session.py Data/aligned/subject0_<stamp>_aligned.npz --drop-channels 2 6 7

Reads the output of align_session.py and writes <subject>_<stamp>_segmented.npz next
to it. Channels are zero-indexed as recorded; dropped channels are removed from every
segment, and "channels" lists the original index of each kept one.

Load it with load_segmented():

    import sys; sys.path.insert(0, "tools")
    from segment_session import load_segmented
    trials, info = load_segmented("Data/aligned/subject0_<stamp>_segmented.npz")
    trials[11]["trial"]                 # 12
    trials[11]["target"]                # 1-8, or 9 for an idle trial
    trials[11]["phases"][3]["emg"]      # move out of trial 12: (nSamples, nKeptChannels)
    info["channels"]                    # original channel index of each column

Each phase (1 holdCenter, 2 cue, 3 moveOut, 4 holdTarget, 5 moveBack, 6 holdEnd, and
7 clench, which runs between 4 and 5 in sessions that have it, not in idle trials) holds:
  emg (n, nKept) int32, t (n,) host Unix s, t_task (n,) s since task start,
  cursor_x/y, planned_x/y (n,), start_sample / end_sample (in the aligned arrays),
  gap_samples (headset samples missing inside the phase).
Each trial holds trial, target, target_x, target_y (NaN in an idle trial) and phases.
"""

import argparse
import json
import os
import re
import sys

import numpy as np

PHASE_NAMES = {1: "holdCenter", 2: "cue", 3: "moveOut", 4: "holdTarget", 5: "moveBack", 6: "holdEnd", 7: "clench"}
OPTIONAL_PHASES = (7,)
_PER_SAMPLE = ("emg", "t", "t_task", "cursor_x", "cursor_y", "planned_x", "planned_y")
_KEY = re.compile(r"^trial(\d+)/phase(\d)/(.+)$")


def segment(d, dropChannels: list[int]) -> tuple[dict, dict]:
    """Flat {key: array} for the output file, and the info dict."""
    nCh = d["emg"].shape[1]
    bad = [c for c in dropChannels if not 0 <= c < nCh]
    if bad:
        raise ValueError(f"channels {bad} out of range 0-{nCh - 1}")
    keep = np.array([c for c in range(nCh) if c not in set(dropChannels)])
    # Times the headset's missing samples would have had: evenly spaced inside each gap
    t = d["t"]
    missingT = np.concatenate([
        t[g - 1] + (t[g] - t[g - 1]) * np.arange(1, n + 1) / (n + 1) for g, n, _ in d["gaps"]
    ]) if len(d["gaps"]) else np.array([])
    spans = {(int(r[1]), int(r[3])): (r[4], r[5]) for r in d["segment_times"] if r[0] == 2}

    trial, phase = d["trial"], d["phase"]
    out = {}
    trials = np.unique(trial[trial > 0])
    for tr in trials:
        inTrial = np.nonzero(trial == tr)[0]
        a, b = inTrial[0], inTrial[-1] + 1
        if len(inTrial) != b - a:
            raise ValueError(f"trial {tr} is not contiguous")
        tgt = int(d["target"][a])
        out[f"trial{tr}/target"] = np.array(tgt)
        out[f"trial{tr}/target_xy"] = np.array([d["target_x"][a], d["target_y"][a]])
        for ph in PHASE_NAMES:
            idx = a + np.nonzero(phase[a:b] == ph)[0]
            if len(idx) == 0:
                if ph in OPTIONAL_PHASES:
                    continue
                raise ValueError(f"trial {tr} has no phase {ph}")
            s, e = int(idx[0]), int(idx[-1]) + 1
            pre = f"trial{tr}/phase{ph}/"
            for name in _PER_SAMPLE:
                arr = d[name][s:e]
                out[pre + name] = arr[:, keep] if name == "emg" else arr
            out[pre + "range"] = np.array([s, e])
            # missing samples whose time falls in this phase (a gap can straddle a boundary)
            t0, t1 = spans[(int(tr), ph)]
            out[pre + "gap_samples"] = np.array(int(np.sum((missingT >= t0) & (missingT < t1))))

    meta = json.loads(str(d["meta"]))
    info = {
        "subject": meta["subject"],
        "stamp": meta["stamp"],
        "fs_estimated": meta["fs_estimated"],
        "channels": keep.tolist(),
        "dropped_channels": sorted(set(dropChannels)),
        "phase_names": PHASE_NAMES,
        "n_trials": int(len(trials)),
    }
    out["info"] = np.array(json.dumps(info))
    return out, info


def load_segmented(path: str) -> tuple[list[dict], dict]:
    """Load a segmented file as a list of trials (in order), each with its phases."""
    d = np.load(path)
    info = json.loads(str(d["info"]))
    info["phase_names"] = {int(k): v for k, v in info["phase_names"].items()}
    trials: dict[int, dict] = {}
    for key in d.files:
        if key == "info":
            continue
        m = _KEY.match(key)
        tr = int(m.group(1)) if m else int(key.split("/")[0][5:])
        t = trials.setdefault(tr, {"trial": tr, "phases": {}})
        if m is None:
            name = key.split("/", 1)[1]
            if name == "target":
                t["target"] = int(d[key])
            else:
                t["target_x"], t["target_y"] = (float(v) for v in d[key])
            continue
        ph, name = int(m.group(2)), m.group(3)
        p = t["phases"].setdefault(ph, {"phase": ph, "name": info["phase_names"][ph]})
        if name == "range":
            p["start_sample"], p["end_sample"] = (int(v) for v in d[key])
        elif name == "gap_samples":
            p["gap_samples"] = int(d[key])
        else:
            p[name] = d[key]
    return [trials[k] for k in sorted(trials)], info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("aligned", help="<subject>_<stamp>_aligned.npz from align_session.py")
    parser.add_argument("--drop-channels", type=int, nargs="*", default=[], metavar="CH",
                        help="zero-indexed channels to remove, e.g. 2 6 7")
    parser.add_argument("--out", help="output path (default: next to the input, _segmented.npz)")
    args = parser.parse_args()

    if not args.aligned.endswith("_aligned.npz"):
        sys.exit("expected a *_aligned.npz file from align_session.py")
    out, info = segment(np.load(args.aligned), args.drop_channels)
    outPath = args.out or args.aligned[: -len("_aligned.npz")] + "_segmented.npz"
    np.savez(outPath, **out)

    trials, _ = load_segmented(outPath)
    lens = {ph: [len(t["phases"][ph]["t"]) / info["fs_estimated"] for t in trials if ph in t["phases"]]
            for ph in PHASE_NAMES}
    gapped = [(t["trial"], ph, p["gap_samples"]) for t in trials for ph, p in t["phases"].items() if p["gap_samples"]]
    print(f"{info['subject']} {info['stamp']}: {info['n_trials']} trials, "
          f"{len(info['channels'])} channels kept {info['channels']} (dropped {info['dropped_channels']})")
    for ph, name in PHASE_NAMES.items():
        if lens[ph]:
            print(f"  phase {ph} {name:<10} {min(lens[ph]):.3f}-{max(lens[ph]):.3f} s ({len(lens[ph])} trials)")
    print(f"  phases containing a headset gap: {gapped or 'none'}")
    print(f"  wrote {outPath} ({os.path.getsize(outPath) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
