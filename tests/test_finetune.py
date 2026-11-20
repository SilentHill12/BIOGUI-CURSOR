"""Fine-tuning a saved CNN on a calibration session (analysis/decoder_quickstart.finetuneCnn, tools/finetune_session.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analysis.decoder_quickstart import CNN, finetuneCnn  # noqa: E402
from finetune_session import setConfigModel  # noqa: E402

N_CH = 4


def checkpoint():
    torch.manual_seed(0)
    model = CNN(N_CH)
    return {"state_dict": model.state_dict(), "cnn_config": model.config,
            "mu": torch.zeros(N_CH), "sd": torch.ones(N_CH), "ymu": torch.tensor([0.1, -0.2]), "ysd": torch.tensor([0.5, 2.0])}


def sequences(n, T=300, seed=0):
    """Inputs on a shifted, scaled day (mean 5, SD 3); velocity from two channels."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        X = 5 + 3 * rng.normal(size=(N_CH, T))
        Y = np.vstack([X[0] - X[1], X[2] - X[3]]) / 6
        out.append((X, Y, np.ones(T, bool)))
    return out


def test_finetune_restandardizes_inputs_keeps_output_scale_and_learns():
    ck = checkpoint()
    original = {k: v.clone() for k, v in ck["state_dict"].items()}
    train, test = sequences(3), sequences(1, seed=1)
    before, (m0, _) = finetuneCnn(ck, train, test, 0, 64, "cpu")
    after, (model, stats) = finetuneCnn(ck, train, test, 60, 64, "cpu")
    Xall = np.hstack([X for X, _, _ in train])
    assert np.allclose(stats["mu"], Xall.mean(1)) and np.allclose(stats["sd"], Xall.std(1), rtol=1e-6)
    assert np.allclose(stats["ymu"], [0.1, -0.2]) and np.allclose(stats["ysd"], [0.5, 2.0])
    assert before[0].shape == after[0].shape == (300, 2)
    Y = test[0][1].T
    assert np.mean((after[0] - Y) ** 2) < 0.5 * np.mean((before[0] - Y) ** 2)
    # The checkpoint's own weights are not changed
    assert all(torch.equal(v, original[k]) for k, v in ck["state_dict"].items())


def test_set_config_model_changes_only_the_decoder_path(tmp_path):
    cfg = tmp_path / "cfg.json"
    text = ('{\r\n  "source": "decoded",\r\n  "decoder": {"path": "models/old.pt", "gain": 1.0, "deadZone": 0.1, '
            '"smoothing": 1},\r\n  "holdTolerance": 0.12\r\n}\r\n')
    cfg.write_bytes(text.encode())
    old = setConfigModel(str(cfg), "models/new_ft.pt")
    assert old == "models/old.pt"
    assert cfg.read_bytes().decode() == text.replace("models/old.pt", "models/new_ft.pt")


# ---------- Config and the module: fine-tuning after a calibration ----------

FT = {"subject": "subject0", "from": "models/m.pt", "closedLoopConfig": "configs/cl.json"}


def test_finetune_config_is_validated(testConfig):
    from biogui.modules.center_out.config import validateCenterOutConfig

    raw = {k: v for k, v in testConfig.items() if k not in ("holdTolerance", "reachTimeout_ms", "decoder")}
    ok, err = validateCenterOutConfig({**raw, "finetune": FT})
    assert ok is not None and ok["finetune"] == FT, err
    assert validateCenterOutConfig(raw)[0]["finetune"] is None
    for bad in ({**FT, "extra": 1}, {"subject": "subject0", "from": "models/m.pt"}, {**FT, "from": "m.json"},
                {**FT, "subject": "a b"}, {**FT, "closedLoopConfig": ""}):
        assert validateCenterOutConfig({**raw, "finetune": bad})[0] is None


def test_finetune_extra_decoders_are_validated(testConfig):
    from biogui.modules.center_out.config import validateCenterOutConfig

    raw = {k: v for k, v in testConfig.items() if k not in ("holdTolerance", "reachTimeout_ms", "decoder")}
    good = [{"kind": "latent_kalman", "closedLoopConfig": "configs/lk.json"},
            {"kind": "linear", "from": "decoders/linear_s.json", "closedLoopConfig": "configs/lin.json"},
            {"kind": "kalman", "from": "decoders/kalman_s.json", "closedLoopConfig": "configs/kf.json"}]
    ok, err = validateCenterOutConfig({**raw, "finetune": {**FT, "decoders": good}})
    assert ok is not None and ok["finetune"]["decoders"] == good, err
    for bad in ({"kind": "cnn", "closedLoopConfig": "c.json"}, {"kind": "linear", "closedLoopConfig": "c.json"},
                {"kind": "linear", "from": "m.pt", "closedLoopConfig": "c.json"},
                {"kind": "latent_kalman", "from": "x.json", "closedLoopConfig": "c.json"}, "linear"):
        assert validateCenterOutConfig({**raw, "finetune": {**FT, "decoders": [bad]}})[0] is None, bad
    assert validateCenterOutConfig({**raw, "finetune": {**FT, "decoders": good[0]}})[0] is None


def test_finetune_command_passes_extra_decoders(qapp):
    from biogui.modules.center_out import CenterOutController

    module = CenterOutController(fullScreen=False)
    settings = {**FT, "decoders": [{"kind": "latent_kalman", "closedLoopConfig": "configs/lk.json"},
                                   {"kind": "kalman", "from": "decoders/k.json", "closedLoopConfig": "configs/kf.json"}]}
    cmd = module.finetuneCommand("D:/x/subj_cursor_session_2026-01-01_00-00-00.json", settings)
    assert cmd[-8:] == ["--also", "latent_kalman", "-", "configs/lk.json", "--also", "kalman", "decoders/k.json",
                        "configs/kf.json"]


def test_session_folder_from_a_decoder_files_session_name():
    from finetune_session import REPO, sessionFolder

    assert sessionFolder("subject0_2026-11-08_16-16-10") == REPO / "sessions" / "subject0" / "2026-11-08_16-16-10"
    assert sessionFolder("subject1_newcoords_2026-11-03_15-05-32") == (
        REPO / "sessions" / "subject1_newcoords" / "2026-11-03_15-05-32")


def test_shipped_calibration_configs_are_valid():
    from biogui.modules.center_out.config import loadCenterOutConfig

    repo = Path(__file__).resolve().parents[1]
    plain, err = loadCenterOutConfig(str(repo / "configs" / "center_out_4_calibration.json"))
    assert plain is not None and plain["finetune"] is None, err
    s0, err = loadCenterOutConfig(str(repo / "configs" / "center_out_4_calibration_subject0.json"))
    assert s0 is not None and s0["finetune"]["subject"] == "subject0", err
    assert (s0["nTrials"], s0["nTargets"], s0["idleTrials"]) == (16, 4, False)
    every, err = loadCenterOutConfig(str(repo / "configs" / "center_out_8_calibration_subject0_all_decoders.json"))
    assert every is not None and [d["kind"] for d in every["finetune"]["decoders"]] == [
        "latent_kalman", "linear", "kalman"], err


def runModule(qapp, tmp_path, config, finishedBeforeStop=True):
    """The real module with fake BIOGUI signals; returns (module, list of startFinetune calls)."""
    import json
    import time

    from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from biogui.modules.center_out import CenterOutController
    from biogui.modules.center_out.schedule import TrialSchedule
    from biogui.modules.center_out.state_machine import TaskStateMachine

    class Ctrl:
        def __init__(self, filePath):
            self.filePath, self.trigger = filePath, None

        def setTrigger(self, value):
            self.trigger = value

    class Main(QObject):
        streamingStarted, streamingStopped, appClosed, streamingControllersChanged = Signal(), Signal(), Signal(), Signal()

        def __init__(self, ctrls):
            super().__init__()
            self.streamingControllers = ctrls

    class Win(QWidget):
        def __init__(self):
            super().__init__()
            self.moduleContainer = QWidget(self)
            QVBoxLayout(self.moduleContainer)

    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(config))
    main, win = Main({"gapwatch": Ctrl(str(tmp_path / "rec" / "subj"))}), Win()
    module = CenterOutController(fullScreen=False, fallbackDir=str(tmp_path / "fallback"))
    calls = []
    module.startFinetune = lambda jsonPath, settings: calls.append((jsonPath, settings))
    module.subscribe(main, win)
    assert module.configWidget.loadConfig(str(path))
    module.configWidget.setEnabledChecked(True)
    main.streamingStarted.emit()
    sm = TaskStateMachine(config, TrialSchedule(config["nTrials"], config["nTargets"], config["seed"]))
    loop = QEventLoop()
    QTimer.singleShot(int(sm.duration_ms + 500) if finishedBeforeStop else 300, loop.quit)
    loop.exec()
    main.streamingStopped.emit()
    # Tear down here, so no window or timer is left for later tests
    module.unsubscribe(main, win)
    win.deleteLater()
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    return module, calls


def test_finished_calibration_starts_finetuning_when_streaming_stops(qapp, testConfig, tmp_path):
    raw = {k: v for k, v in testConfig.items() if k not in ("holdTolerance", "reachTimeout_ms", "decoder")}
    module, calls = runModule(qapp, tmp_path, {**raw, "finetune": FT})
    assert calls == [(module.logger.jsonPath, FT)]


def test_stopped_calibration_or_plain_session_does_not_finetune(qapp, testConfig, tmp_path):
    raw = {k: v for k, v in testConfig.items() if k not in ("holdTolerance", "reachTimeout_ms", "decoder")}
    _, calls = runModule(qapp, tmp_path / "a", {**raw, "finetune": FT}, finishedBeforeStop=False)
    assert calls == []
    _, calls = runModule(qapp, tmp_path / "b", raw)
    assert calls == []


def test_finetune_command_and_result_in_the_panel(qapp, monkeypatch):
    from biogui.modules.center_out import CenterOutController
    from biogui.modules.center_out.controller import REPO_DIR

    module = CenterOutController(fullScreen=False)
    cmd = module.finetuneCommand("D:/x/subj_cursor_session_2026-01-01_00-00-00.json", FT)
    assert cmd[0].endswith("finetune_session.py") and cmd[1].endswith(".json")
    assert cmd[2:] == ["--subject", "subject0", "--from", "models/m.pt", "--config", "configs/cl.json"]

    loaded = []
    monkeypatch.setattr(module.configWidget, "loadConfig", lambda p: loaded.append(p) or True)
    module._finetuneSettings = FT
    module._finetuneLines = ["check, each block scored by a model fine-tuned on the other(s):",
                             "  as is              40%     30%           50%",
                             "  fine-tuned         80%     70%           90%", "saved models/m_ft_x.pt (fine-tuned 150 epochs on 16 trials)"]
    module._onFinetuneFinished(0, __import__("PySide6.QtCore", fromlist=["QProcess"]).QProcess.NormalExit)
    assert loaded == [str(REPO_DIR / "configs/cl.json")]
    status = module.configWidget.statusLabel.text()
    assert "models/m_ft_x.pt" in status and "fine-tuned 80% 70% 90%" in status and "ready for the closed loop" in status
