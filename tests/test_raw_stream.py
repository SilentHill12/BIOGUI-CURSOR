"""StreamingController's raw EMG signal, the live decoder's input."""

import glob
import struct

import numpy as np
import pytest

from biogui.controllers.streaming_controller import StreamingController
from biogui.data_sources.base import DataSourceType


def decode(data):
    """Two channels: a DC offset, so a high-pass filter visibly changes the values."""
    return {"emg": np.full((50, 2), 1000.0, dtype=np.float32)}


def make(filePath, port):
    sigs = {"emg": {"fs": 2000, "nCh": 2, "filtType": "highpass", "freqs": [10.0], "filtOrder": 4}}
    args = {"dataSourceType": DataSourceType.TCP, "socketPort": port, "packetSize": 8, "startSeq": [], "stopSeq": []}
    return StreamingController(args, decode, filePath, sigs)


@pytest.mark.parametrize("record", [False, True])
def test_raw_signal_is_unfiltered_and_start_stop_repeats(qapp, tmp_path, record):
    ctrl = make(str(tmp_path / "rec") if record else None, 33351 + record)
    for _ in range(2):  # stop must disconnect cleanly, or the second start would double-deliver
        raw, shown = [], []
        ctrl.startStreaming()
        ctrl.rawSignalsReady.connect(raw.append)
        ctrl.signalsReady.connect(shown.append)
        ctrl._preprocessor.preprocess(struct.pack("<d", 0.0))
        qapp.processEvents()
        ctrl.stopStreaming()
        ctrl.rawSignalsReady.disconnect(raw.append)
        ctrl.signalsReady.disconnect(shown.append)
        assert len(raw) == 1 and len(shown) == 1
        assert np.all(raw[0][0].data == 1000.0)
        assert not np.allclose(shown[0][0].data, 1000.0)
    if record:
        assert glob.glob(str(tmp_path / "rec_*.bio"))
    ctrl.onAppExit()
