"""The fake headset's bytes must decode to exactly what was recorded."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from fake_gapwatch import BLOCK_BYTES, encode_packet  # noqa: E402

spec = importlib.util.spec_from_file_location("interface_gapwatch", REPO / "interfaces" / "interface_gapwatch.py")
gapwatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gapwatch)


def test_round_trip_through_the_real_decoder():
    rng = np.random.default_rng(0)
    # EMG values as a real decode gives them: 24-bit ADC counts converted to mV, float32
    adc = rng.integers(-(2**23), 2**23 - 1, (200, 16))
    adc[0] = [-(2**23), 2**23 - 1, 0, -1] * 4
    emg = (adc * 4 / (3 * (2**23 - 1)) * 1000).astype(np.float32)
    battery = rng.integers(0, 255, 40)
    counter = (np.arange(40) + 250) % 256  # wraps, as the device's does
    ts = 1_793_310_685_354_704 + np.arange(40) * 2507

    packet = encode_packet(emg, battery, counter, ts)
    assert len(packet) == gapwatch.packetSize == 40 * BLOCK_BYTES

    out = gapwatch.decodeFn(packet)
    assert np.array_equal(out["emg"], emg)
    assert np.array_equal(out["battery"][:, 0], battery)
    assert np.array_equal(out["counter"][:, 0], counter)
    assert np.array_equal(out["ts"][:, 0], ts)
