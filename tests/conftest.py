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
