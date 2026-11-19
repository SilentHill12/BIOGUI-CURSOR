"""
Fake GAPWatch: streams a recorded .bio to BIOGUI over TCP, in the headset's byte format.

    python tools/fake_gapwatch.py sessions/subject0/2026-10-29_14-51-18

Start BIOGUI, press Start streaming, then run this (or the other way around: it keeps
trying to connect until BIOGUI is listening). Like the headset, it connects to BIOGUI's
port, waits for the start command, sends packets at the recording's pace, and stops on
the stop command. BIOGUI runs exactly as with the headset, from the socket onward.

Options: --port (default 3333), --delay (seconds between the start command and the
first packet; the real headset took about 6.7 s in the first session), --start-packet.
"""

import argparse
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

BLOCKS_PER_PACKET = 40
SAMPLES_PER_BLOCK = 5
BLOCK_BYTES = 252
START_COMMAND = b"="
STOP_COMMAND = b":"
MV_TO_ADC = 3 * (2**23 - 1) / 4 / 1000  # the inverse of interface_gapwatch.decodeFn


def encode_packet(emg: np.ndarray, battery: np.ndarray, counter: np.ndarray, ts: np.ndarray) -> bytes:
    """One packet's bytes: 40 blocks of 5 samples x 16 channels (24-bit), battery, counter, timestamp."""
    adc = np.rint(np.asarray(emg, dtype=np.float64) * MV_TO_ADC).astype(np.int64)
    raw = (adc & 0xFFFFFF).astype(">u4").tobytes()
    emgBytes = b"".join(raw[i + 1 : i + 4] for i in range(0, len(raw), 4))
    perBlock = SAMPLES_PER_BLOCK * emg.shape[1] * 3
    out = bytearray()
    for b in range(len(ts)):
        out += emgBytes[b * perBlock : (b + 1) * perBlock]
        out += struct.pack("<B", int(battery[b]))
        out += struct.pack(">H", int(counter[b]))
        out += b"\x00"
        out += struct.pack("<Q", int(ts[b]))
    return bytes(out)


def connect(port: int, timeout_s: float = 300.0) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except OSError:
            if time.monotonic() > deadline:
                sys.exit(f"nothing listening on port {port}; is BIOGUI streaming?")
            time.sleep(0.2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="session folder with a .bio")
    ap.add_argument("--port", type=int, default=3333)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--start-packet", type=int, default=0)
    args = ap.parse_args()

    from align_session import findSessionFiles
    from check_trigger_alignment import readBio

    _, _, bioPath = findSessionFiles(args.folder)
    bio = readBio(bioPath)
    sig = bio["signals"]
    acq = bio["acq_ts"]
    emg, bat, cnt, ts = sig["emg"]["data"], sig["battery"]["data"], sig["counter"]["data"], sig["ts"]["data"]

    print(f"{bioPath}: {len(acq)} packets, {(acq[-1] - acq[0]) / 60:.1f} min. Waiting for BIOGUI on port {args.port}...",
          flush=True)
    sock = connect(args.port)
    print("Connected, waiting for the start command...", flush=True)
    received = b""
    sock.settimeout(None)
    while START_COMMAND not in received:
        data = sock.recv(64)
        if not data:
            sys.exit("BIOGUI closed the connection before starting")
        received += data
    time.sleep(args.delay)
    print("Streaming.", flush=True)

    sock.setblocking(False)
    t0, first = time.perf_counter(), args.start_packet
    sent = 0
    try:
        for i in range(first, len(acq)):
            wait = t0 + (acq[i] - acq[first]) - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            try:
                if STOP_COMMAND in sock.recv(64):
                    print(f"Stop command after {sent} packets.")
                    return
            except BlockingIOError:
                pass
            a, b = i * BLOCKS_PER_PACKET, (i + 1) * BLOCKS_PER_PACKET
            packet = encode_packet(emg[a * SAMPLES_PER_BLOCK : b * SAMPLES_PER_BLOCK], bat[a:b, 0], cnt[a:b, 0], ts[a:b, 0])
            sock.setblocking(True)
            sock.sendall(packet)
            sock.setblocking(False)
            sent += 1
        print(f"End of the recording after {sent} packets.")
    except OSError as e:
        print(f"Connection ended after {sent} packets ({e}).")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
