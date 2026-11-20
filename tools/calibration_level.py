"""
The running level of a calibration, to hold it fixed in the closed loop ("decoder.fixedLevel").

    python tools/calibration_level.py sessions/subject0/<calibration stamp> models/<model>.pt [--config <closed-loop config>]

Live, the inputs are divided by a running level: a 30 s average of the overall EMG envelope.
During a closed loop with little rest it climbs with sustained effort, so the same effort gives a
smaller loudness input (slower cursor). This feeds the calibration's packets through the model's
own live features (as live_envelopes does), takes the level (raw RMS, the mean over kept channels)
over the trial windows, and prints its median: the level the model saw while it was calibrated.
With --config, it writes that value as decoder.fixedLevel in the closed-loop config.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def calibrationLevel(folder: str, model: str) -> tuple[float, np.ndarray]:
    """Median level (raw RMS) over the calibration's trial windows, and the per-window levels."""
    from align_session import findSessionFiles
    from check_trigger_alignment import readBio
    from train_placeholder_decoder import packets

    from biogui.modules.center_out.decoder import loadDecoder

    folder = Path(folder)
    aligned = REPO / "Data" / "aligned" / f"{folder.parent.name}_{folder.name}_aligned.npz"
    if not aligned.exists():
        import subprocess
        subprocess.run([sys.executable, str(REPO / "tools" / "align_session.py"), str(folder)], check=True)
    d = np.load(aligned)
    meta = json.loads(str(d["meta"]))
    seg = d["segment_times"]
    startEnd = seg[seg[:, 0] == 1][:, 5].max() - meta["taskStart_wall_s"] if (seg[:, 0] == 1).any() else 0.0
    toTask = lambda us: us / 1e6 + meta["headset_to_host_offset_s"] - meta["taskStart_wall_s"]  # noqa: E731

    _, live, _ = loadDecoder(str(model))
    L, T = [], []
    for emg, ts, _ in packets(readBio(findSessionFiles(str(folder))[2])):
        if toTask(float(ts[0, 0])) >= startEnd:
            live.finishCalibration()
        for w in live.process(emg, ts):
            if w.x is not None:
                L.append(live.rawLevel)
                T.append(toTask(w.device_ts_us))
    L, T = np.array(L), np.array(T)
    idx = np.clip(np.searchsorted(d["t_task"], T), 0, len(d["t_task"]) - 1)
    inTrials = d["trial"][idx] > 0
    if not inTrials.any():
        sys.exit("no trial windows in the calibration")
    return float(np.median(L[inTrials])), L[inTrials]


def setFixedLevel(configPath: str, level: float) -> None:
    """Write decoder.fixedLevel into a closed-loop config, keeping the file's layout."""
    text = Path(configPath).read_text(encoding="utf-8")
    value = f"{level:.6g}"
    if re.search(r'"fixedLevel"\s*:\s*[-0-9.eE+]+', text):
        text = re.sub(r'"fixedLevel"\s*:\s*[-0-9.eE+]+', f'"fixedLevel": {value}', text)
    else:
        text, n = re.subn(r'("decoder"\s*:\s*\{)', rf'\1"fixedLevel": {value}, ', text, count=1)
        if not n:
            sys.exit(f"no decoder entry in {configPath}")
    Path(configPath).write_text(text, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("calibration", help="kept calibration folder, sessions/<subject>/<stamp>")
    p.add_argument("model", help="the decoder the closed loop will run (.pt or .json)")
    p.add_argument("--config", help="closed-loop config to write decoder.fixedLevel into")
    args = p.parse_args()
    level, series = calibrationLevel(args.calibration, args.model)
    print(f"calibration level {level:.6g} (raw RMS; trial windows 10-90%: "
          f"{np.percentile(series, 10):.4g}-{np.percentile(series, 90):.4g}, {len(series)} windows)")
    if args.config:
        setFixedLevel(args.config, level)
        print(f"set decoder.fixedLevel = {level:.6g} in {args.config}")


if __name__ == "__main__":
    main()
