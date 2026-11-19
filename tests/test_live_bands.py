"""live_features "bands": spectral-shape inputs, independent of packet size and of amplitude."""

import numpy as np

from biogui.modules.center_out.live_features import LiveFeatures

FS = 1994.0
SPEC = {"fs": FS, "log_inputs": True, "ratios": True, "level_input": True, "bands": [[20, 80], [80, 200], [200, 500]]}


def stream(sig, perPacket):
    """A first packet of 1000 samples (skipped as start-up garbage), then packets of `perPacket` samples, with
    one timestamp per 5 samples."""
    period = 5 / FS * 1e6
    for a in [0] + list(range(1000, len(sig), perPacket)):
        n = 1000 if a == 0 else perPacket
        emg = sig[a:a + n]
        yield a, emg, (a // 5 + np.arange(len(emg) // 5)) * period


def run(sig, perPacket=200):
    live = LiveFeatures(list(range(sig.shape[1])), SPEC)
    out = []
    for a, emg, ts in stream(sig, perPacket):
        if a >= 12000:  # calibrate on the first 6 s, whatever the packet size
            live.finishCalibration()
        out += [w.x for w in live.process(emg, ts) if w.x is not None]
    return live, np.array(out)


def test_band_inputs_have_the_right_size_and_follow_the_spectrum():
    t = np.arange(int(20 * FS)) / FS
    rng = np.random.default_rng(0)
    sig = np.column_stack([100 * np.sin(2 * np.pi * 100 * t), 100 * np.sin(2 * np.pi * 330 * t)]) + rng.normal(size=(len(t), 2))
    live, X = run(sig)
    assert X.shape[1] == live.inputSize == 2 * 4 + 1
    shape = X[-50:, 3:].mean(0).reshape(3, 2)  # (band, channel)
    assert np.argmax(shape[:, 0]) == 1 and np.argmax(shape[:, 1]) == 2  # 100 Hz -> 80-200, 330 Hz -> 200-500 (off the 60 Hz notches)
    assert shape[1, 0] > -0.2 and shape[2, 1] > -0.2  # most power is in its band: log ratio near 0


def test_band_inputs_do_not_depend_on_packet_size_or_amplitude():
    rng = np.random.default_rng(1)
    sig = rng.normal(size=(int(15 * FS) // 1000 * 1000, 3)) * [1, 2, 3]
    _, A = run(sig, 200)
    _, B = run(sig, 1000)
    n = min(len(A), len(B))
    assert np.allclose(A[-n + 40:], B[-n + 40:], atol=1e-6)
    _, C = run(sig * 7.0, 200)
    assert np.allclose(A[:, 4:], C[:, 4:], atol=1e-6)  # band shapes ignore overall gain


def test_time_domain_features_match_their_definitions_and_leave_default_inputs_alone():
    rng = np.random.default_rng(3)
    sig = rng.normal(size=(int(12 * FS) // 1000 * 1000, 3)) * [1, 2, 3]
    base = {k: v for k, v in SPEC.items() if k != "bands"}
    a = LiveFeatures([0, 1, 2], base)
    b = LiveFeatures([0, 1, 2], {**base, "td_features": ["mav", "zc", "ll", "energy"]})
    XA, XB, last = [], [], None
    for s, emg, ts in stream(sig, 200):
        if s >= 12000 // 2:
            a.finishCalibration()
            b.finishCalibration()
        XA += [w.x for w in a.process(emg, ts) if w.x is not None]
        XB += [w.x for w in b.process(emg, ts) if w.x is not None]
        last = b._raw[-b._winN:]
    XA, XB = np.array(XA), np.array(XB)
    assert XB.shape[1] == b.inputSize == 4 + 4 * 3
    assert np.array_equal(XA, XB[:, :4])  # the RMS inputs are unchanged
    mav, zc, ll, en = (XB[-1, 4 + 3 * i: 7 + 3 * i] for i in range(4))
    rmsRatio = XB[-1, :3]
    assert np.allclose(en, 2 * rmsRatio, atol=1e-9)  # energy repeats the RMS input
    want = np.log(np.abs(last).mean(0))
    assert np.allclose(mav, want - want.mean(), atol=1e-9)
    want = np.log(np.abs(np.diff(last, axis=0)).mean(0))
    assert np.allclose(ll, want - want.mean(), atol=1e-9)
    crossings = (np.signbit(last[1:]) != np.signbit(last[:-1])).sum(0)
    assert np.allclose(zc, crossings / (len(last) / FS) / 100)
