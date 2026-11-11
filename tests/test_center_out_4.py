"""Four cardinal targets, idle trials and the clench phase; old sessions unchanged."""

import json
from collections import Counter

import pytest

from conftest import REPO

from biogui.modules.center_out.config import loadCenterOutConfig, validateCenterOutConfig
from biogui.modules.center_out.schedule import IDLE_TARGET, TrialSchedule
from biogui.modules.center_out.session_log import SessionLogger
from biogui.modules.center_out.state_machine import (
    CLENCH,
    CUE,
    HOLD_CENTER,
    HOLD_END,
    HOLD_TARGET,
    MOVE_BACK,
    MOVE_OUT,
    TaskStateMachine,
    trialTrigger,
)


@pytest.fixture
def config4():
    cfg, err = loadCenterOutConfig(str(REPO / "configs" / "center_out_4.json"))
    assert cfg is not None, err
    cfg["seed"] = 7
    return cfg


def build(cfg):
    schedule = TrialSchedule(cfg["nTrials"], cfg["nTargets"], cfg["seed"], cfg["idleTrials"])
    return schedule, TaskStateMachine(cfg, schedule)


def segmentsOf(sm, trial):
    return [s for s in sm.segments if s.kind == "trial" and s.trial == trial]


def firstTrial(schedule, wantIdle):
    return next(i + 1 for i, t in enumerate(schedule.targets) if (t == IDLE_TARGET) == wantIdle)


def test_targets_are_the_four_cardinal_directions(config4):
    _, sm = build(config4)
    r = config4["radius"]
    assert sm.targetPositions == {1: (r, 0.0), 2: (0.0, r), 3: (-r, 0.0), 4: (0.0, -r)}


def test_every_condition_equally_often(config4):
    schedule, _ = build(config4)
    assert Counter(schedule.targets) == {1: 13, 2: 13, 3: 13, 4: 13, IDLE_TARGET: 13}
    assert all(a != b for a, b in zip(schedule.targets, schedule.targets[1:]))
    for i in range(0, 65, 5):
        assert sorted(schedule.targets[i:i + 5]) == [1, 2, 3, 4, IDLE_TARGET]


def test_schedule_without_idle_is_what_it_always_was():
    # The order old sessions were recorded with must still rebuild from their seed
    assert TrialSchedule(64, 8, 12345).targets == TrialSchedule(64, 8, 12345, idle=False).targets
    assert IDLE_TARGET not in TrialSchedule(64, 8, 12345).targets


def test_reach_clenches_between_hold_and_return(config4):
    schedule, sm = build(config4)
    segs = segmentsOf(sm, firstTrial(schedule, wantIdle=False))
    assert [s.phase for s in segs] == [HOLD_CENTER, CUE, MOVE_OUT, HOLD_TARGET, CLENCH, MOVE_BACK, HOLD_END]
    clench = next(s for s in segs if s.phase == CLENCH)
    assert clench.duration_ms == config4["phases_ms"]["clench"]
    assert clench.trigger == trialTrigger(clench.trial, clench.target, CLENCH)


def test_cursor_stays_on_target_during_clench_then_returns(config4):
    schedule, sm = build(config4)
    segs = segmentsOf(sm, firstTrial(schedule, wantIdle=False))
    clench = next(s for s in segs if s.phase == CLENCH)
    tx, ty = sm.targetPositions[clench.target]
    for t_ms in (clench.start_ms, clench.start_ms + 500, clench.end_ms - 1):
        state = sm.stateAt(t_ms / 1000)
        assert state.phase == CLENCH and state.targetLit
        assert (state.planned_x, state.planned_y) == (tx, ty)
    after = sm.stateAt(clench.end_ms / 1000)
    assert after.phase == MOVE_BACK
    assert (after.planned_x, after.planned_y) == pytest.approx((tx, ty))


def test_idle_trial_keeps_cursor_at_center_without_clench(config4):
    schedule, sm = build(config4)
    trial = firstTrial(schedule, wantIdle=True)
    segs = segmentsOf(sm, trial)
    assert [s.phase for s in segs] == [HOLD_CENTER, CUE, MOVE_OUT, HOLD_TARGET, MOVE_BACK, HOLD_END]
    assert {s.trigger for s in segs} == {trial * 100 + IDLE_TARGET * 10 + s.phase for s in segs}
    for seg in segs:
        state = sm.stateAt((seg.start_ms + seg.duration_ms / 2) / 1000)
        assert (state.planned_x, state.planned_y) == (0.0, 0.0)
        assert not state.targetLit
        assert state.target_x is None and state.target_y is None


def test_trigger_digits_stay_decodable(config4):
    _, sm = build(config4)
    for seg in sm.segments:
        if seg.kind == "trial":
            assert seg.trigger // 100 == seg.trial
            assert (seg.trigger // 10) % 10 == seg.target
            assert seg.trigger % 10 == seg.phase


@pytest.mark.parametrize("change, message", [
    ({"task": "center_out_8"}, "nTargets"),
    ({"task": "center_out_3", "nTargets": 3}, "task"),
    ({"idleTrials": "yes"}, "idleTrials"),
])
def test_bad_configs_are_refused(config4, change, message):
    cfg, err = validateCenterOutConfig({**config4, **change})
    assert cfg is None and message in err


def test_closed_loop_refuses_idle_but_allows_clench(config4):
    decoded = {**config4, "source": "decoded", "start_ms": 15000, "holdTolerance": 0.1, "reachTimeout_ms": 8000,
               "decoder": {"path": "x.pt", "gain": 1, "deadZone": 0, "smoothing": 1}}
    cfg, err = validateCenterOutConfig(decoded)  # idleTrials is true in center_out_4.json
    assert cfg is None and "open-loop" in err
    cfg, err = validateCenterOutConfig({**decoded, "idleTrials": False})  # the clench phase alone is fine
    assert cfg is not None, err
    assert "clench" in cfg["phases_ms"]


def test_eight_target_config_is_unchanged(config):
    assert config["idleTrials"] is False and "clench" not in config["phases_ms"]
    sm = TaskStateMachine(config, TrialSchedule(config["nTrials"], config["nTargets"], config["seed"]))
    assert {s.phase for s in sm.segments if s.kind == "trial"} == {1, 2, 3, 4, 5, 6}
    assert {s.target for s in sm.segments if s.kind == "trial"} == set(range(1, 9))


def test_session_file_records_the_codes(config4, tmp_path):
    schedule, sm = build(config4)
    logger = SessionLogger(str(tmp_path / "log.csv"), str(tmp_path / "session.json"), config4, schedule, sm)
    logger.begin(0.0, 0.0)
    trial = firstTrial(schedule, wantIdle=True)
    logger.logFrame(0.0, 0.0, sm.stateAt(segmentsOf(sm, trial)[0].start_ms / 1000), (0.0, 0.0), "scripted")
    logger.close("completed")
    session = json.load(open(tmp_path / "session.json", encoding="utf-8"))
    assert session["triggerCodes"]["idleTarget"] == IDLE_TARGET
    assert session["triggerCodes"]["clenchPhase"] == CLENCH
    assert session["targetOrder"] == schedule.targets
