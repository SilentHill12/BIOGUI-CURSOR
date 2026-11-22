"""Free cursor (pursuit.FreeCursorStateMachine): config, timeline, logging."""

import json

import pytest

from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.pursuit import FreeCursorStateMachine, PursuitSchedule
from biogui.modules.center_out.session_log import SessionLogger
from biogui.modules.center_out.state_machine import MOVE_OUT, START_TRIGGER, trialTrigger

BASE = {"task": "free_cursor", "duration_s": 30, "cursorSize": 0.06, "start_ms": 10000, "source": "decoded",
        "decoder": {"path": "models/x.pt", "gain": 1.0, "deadZone": 0.1, "smoothing": 1, "kalmanTau_s": 0.2}}


def test_config_valid_and_filled():
    out, err = validateCenterOutConfig(dict(BASE))
    assert err == ""
    assert out["nTrials"] == 1 and out["targetSize"] == 0.06 and out["finetune"] is None


@pytest.mark.parametrize("change, message", [
    ({"source": "scripted"}, "closed loop only"),
    ({"duration_s": 0}, "duration_s"),
    ({"start_ms": 5000}, "start_ms"),
    ({"nTrials": 4}, "unknown keys"),
    ({"decoder": {"path": "x.pt"}}, "decoder"),
])
def test_config_rejects(change, message):
    out, err = validateCenterOutConfig({**BASE, **change})
    assert out is None and message in err


def test_missing_key():
    cfg = dict(BASE)
    del cfg["duration_s"]
    assert "missing" in validateCenterOutConfig(cfg)[1]


def test_timeline_and_log(tmp_path):
    config, _ = validateCenterOutConfig(dict(BASE))
    sched = PursuitSchedule(1, 0)
    sm = FreeCursorStateMachine(config, sched)
    logger = SessionLogger(str(tmp_path / "cursor_log_x.csv"), str(tmp_path / "s.json"), config, sched, sm)
    logger.begin(0.0, 0.0)
    kinds, recentered, t = [], 0, 0.0
    while t < 60:
        s = sm.update(t, (0.3, -0.2))
        kinds.append(s.kind)
        recentered += s.recenter
        if s.kind == "done":
            break
        assert not s.targetLit and s.target_x is None
        assert s.cursorLive == (s.kind == "trial")
        if s.kind == "trial":
            assert s.phase == MOVE_OUT and s.trigger == trialTrigger(1, 0, MOVE_OUT)
        else:
            assert s.trigger == START_TRIGGER
        sm.click()  # selects nothing
        logger.logFrame(t, t * 1000, s, (0.3, -0.2), "decoded")
        t += 0.01
    logger.close("completed")
    assert kinds[0] == "start" and kinds[-1] == "done" and "trial" in kinds and recentered == 1
    assert abs(t - 40.0) < 0.02  # 10 s START + 30 s free
    assert sm.duration_s == 40.0
    js = json.loads((tmp_path / "s.json").read_text())
    assert js["trials"] == [] and js["targetPositions"] == {}
    assert [s["kind"] for s in js["segments"]] == ["start", "trial", "done"]  # as random pursuit ends
