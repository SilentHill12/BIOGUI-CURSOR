"""
Mark a center-out session as kept: copy its files from Data/ into
sessions/<subject>/<stamp>/, which git tracks (Data/ is not).

    python tools/keep_session.py Data/subject0/cursor_subject0_cursor_session_<stamp>.json --subject S01

Copies, unchanged:
- the session file (.json) and the frame log (.csv);
- the .bio recording of every data source in the session. BIOGUI names a .bio by
  the time streaming stopped, so the recording is the first .bio from the same
  path stamped at or after the session's start.

Refuses sessions whose status is not "finished" (stopped early, or still running),
recordings with no samples (headset not streaming), and a destination that
already exists. Prints the git commands to commit the result.
"""

import argparse
import datetime
import glob
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SESSIONS_DIR = REPO / "sessions"
STAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
_SESSION_RE = re.compile(r"^(?P<prefix>.*)cursor_session_(?P<stamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.json$")
_BIO_RE = re.compile(r"_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.bio$")


def bioSamples(path: str) -> int:
    """Number of base-rate samples in a .bio file (0 if nothing was recorded)."""
    with open(path, "rb") as f:
        header = f.read(12)
    if len(header) < 12:
        return 0
    return struct.unpack("<IfI", header)[2]


def findBio(recordingBase: str, start: datetime.datetime) -> str | None:
    """First .bio of a recording path stamped at or after the session start."""
    candidates = []
    for path in glob.glob(glob.escape(recordingBase) + "_*.bio"):
        m = _BIO_RE.search(path)
        if m is None or os.path.dirname(path) != os.path.dirname(recordingBase):
            continue
        if os.path.basename(path)[: -len(m.group(0))] != os.path.basename(recordingBase):
            continue
        stamp = datetime.datetime.strptime(m.group(1), STAMP_FORMAT)
        if stamp >= start:
            candidates.append((stamp, path))
    return min(candidates)[1] if candidates else None


def fail(message: str) -> None:
    print(f"keep_session: {message}", file=sys.stderr)
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", help="cursor_session_<stamp>.json of the session to keep")
    parser.add_argument("--subject", required=True, help="subject ID, used as the folder name (e.g. S01)")
    parser.add_argument("--sessions-dir", default=str(SESSIONS_DIR), help=argparse.SUPPRESS)  # for testing
    args = parser.parse_args()
    sessionsDir = Path(args.sessions_dir)

    jsonPath = os.path.abspath(args.session)
    m = _SESSION_RE.match(os.path.basename(jsonPath))
    if m is None:
        fail(f"{jsonPath} is not a cursor_session_<stamp>.json file")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.subject):
        fail("--subject may only contain letters, digits, '_' and '-'")
    stamp = m.group("stamp")
    start = datetime.datetime.strptime(stamp, STAMP_FORMAT)

    with open(jsonPath, encoding="utf-8") as f:
        session = json.load(f)
    if session.get("status") != "finished":
        fail(f"status is {session.get('status')!r} ({session.get('endReason')}), not 'finished'; not kept")

    files = [jsonPath]
    csvPath = os.path.join(os.path.dirname(jsonPath), f"{m.group('prefix')}cursor_log_{stamp}.csv")
    if not os.path.exists(csvPath):
        fail(f"frame log not found: {csvPath}")
    files.append(csvPath)
    decoderPath = csvPath.replace("cursor_log_", "cursor_decoder_")
    if os.path.exists(decoderPath):  # closed-loop sessions
        files.append(decoderPath)

    recordings = session.get("recordings", {})
    if not recordings:
        fail("the session has no recording path (no data source was recording); nothing to keep")
    for name, base in recordings.items():
        bio = findBio(base, start)
        if bio is None:
            fail(f"no .bio found for {name} at {base}_<stamp>.bio stamped after {stamp}")
        if bioSamples(bio) == 0:
            fail(f"{bio} has no samples (was the headset streaming?); not kept")
        files.append(bio)

    dest = sessionsDir / args.subject / stamp
    if dest.exists():
        fail(f"{dest} already exists")
    dest.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, dest / os.path.basename(path))
        print(f"  {os.path.basename(path)}  ({os.path.getsize(path) / 1e6:.1f} MB)")

    rel = dest.relative_to(REPO).as_posix() if dest.is_relative_to(REPO) else dest.as_posix()
    print(f"\nKept in {rel}. To upload:\n")
    print(f'  git add "{rel}"')
    print(f'  git commit -m "Add center-out session {args.subject} {stamp}"')
    print("  git push")


if __name__ == "__main__":
    main()
