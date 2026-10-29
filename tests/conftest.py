import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from biogui.modules.center_out.config import loadCenterOutConfig  # noqa: E402


@pytest.fixture
def config():
    cfg, err = loadCenterOutConfig(str(REPO / "configs" / "center_out_8.json"))
    assert cfg is not None, err
    # Pin the timing the tests are written for; the config file's timing is free to change.
    cfg["phases_ms"] = {"holdCenter": 1000, "cue": 500, "moveOut": 1000, "holdTarget": 1000, "moveBack": 1000, "holdEnd": 500}
    cfg["rest_ms"] = 2000
    cfg["start_ms"] = 10000
    cfg["nTrials"] = 64
    cfg["seed"] = 12345
    return cfg


@pytest.fixture
def testConfig():
    cfg, err = loadCenterOutConfig(str(REPO / "configs" / "center_out_test.json"))
    assert cfg is not None, err
    return cfg


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
