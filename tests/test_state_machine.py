import math

import pytest

from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.schedule import TrialSchedule
from biogui.modules.center_out.state_machine import (
    REST_TRIGGER,
    TaskStateMachine,
    minimumJerk,
    trialTrigger,
)

PHASES = [1000, 500, 1000, 1000, 1000, 500]


@pytest.fixture
def sm(config):
    return TaskStateMachine(config, TrialSchedule(64, 8, config["seed"]))


def test_total_duration(sm):
    # start + 64 trials x 5 s + 63 rests x 2 s
    assert sm.duration_ms == 10000 + 64 * 5000 + 63 * 2000


def test_phase_boundaries_exact(sm):
    t0 = 10000  # end of START
    for trialIdx in range(64):
        start = t0 + trialIdx * 7000
        bounds = [start]
        for d in PHASES:
            bounds.append(bounds[-1] + d)
        for phase in range(1, 7):
            b = bounds[phase - 1]
            assert sm.stateAt(b / 1000).phase == phase
            assert sm.stateAt(b / 1000).trial == trialIdx + 1
            before = sm.stateAt(b / 1000 - 1e-6)
            if phase > 1:
                assert before.phase == phase - 1
            elif trialIdx > 0:
                assert before.kind == "rest"
            else:
                assert before.kind == "start"
        if trialIdx < 63:
            assert sm.stateAt(bounds[6] / 1000).kind == "rest"
            assert sm.stateAt((bounds[6] + 2000) / 1000 - 1e-6).kind == "rest"
    assert sm.stateAt(sm.duration_ms / 1000).kind == "done"
    assert sm.stateAt(sm.duration_ms / 1000 - 1e-6).phase == 6


def test_triggers(sm):
    assert sm.stateAt(0).trigger == 0
    s = sm.stateAt(10 + 7 * 11 + 3.2)  # trial 12, phase 4 (starts at 2.5 s)
    assert (s.trial, s.phase) == (12, 4)
    assert s.trigger == 1200 + s.target * 10 + 4
    assert trialTrigger(12, 3, 4) == 1234
    assert sm.stateAt(10 + 5.5).trigger == REST_TRIGGER


def test_minimum_jerk_values():
    assert minimumJerk(0, 1, 0) == 0
    assert minimumJerk(0, 1, 1) == 1
    assert minimumJerk(0, 1, 0.5) == pytest.approx(0.5)
    assert minimumJerk(0.7, 0, 0.5) == pytest.approx(0.35)
    # Smooth start: zero velocity at the ends
    eps = 1e-4
    assert minimumJerk(0, 1, eps) / eps == pytest.approx(0, abs=1e-6)


def test_planned_path_endpoints_and_midpoints(sm):
    for trialIdx in (0, 17, 63):
        start = 10 + trialIdx * 7
        s = sm.stateAt(start)
        tx, ty = s.target_x, s.target_y
        assert math.hypot(tx, ty) == pytest.approx(0.7)
        out0, out1 = start + 1.5, start + 2.5
        back0, back1 = start + 3.5, start + 4.5
        mid = sm.stateAt(out0 + 0.5)
        assert (mid.planned_x, mid.planned_y) == pytest.approx((tx / 2, ty / 2))
        mid = sm.stateAt(back0 + 0.5)
        assert (mid.planned_x, mid.planned_y) == pytest.approx((tx / 2, ty / 2))
        assert (sm.stateAt(out0).planned_x, sm.stateAt(out0).planned_y) == (0.0, 0.0)
        hold = sm.stateAt(out1)
        assert (hold.planned_x, hold.planned_y) == (tx, ty)
        end = sm.stateAt(back1)
        assert (end.planned_x, end.planned_y) == (0.0, 0.0)


def test_position_continuous(sm):
    # Max step between samples 1 ms apart over a whole trial plus rest: the peak
    # min-jerk speed is 1.875 * 0.7 / 1 s = 1.3125 units/s, so 1.3125e-3 per ms.
    for trialIdx in (0, 31):
        start_ms = 10000 + trialIdx * 7000 - 5
        prev = None
        for ms in range(start_ms, start_ms + 7010):
            s = sm.stateAt(ms / 1000)
            p = (s.planned_x, s.planned_y)
            if prev is not None:
                assert math.dist(p, prev) <= 1.3125e-3 + 1e-9
            prev = p


def test_lit_phases(sm):
    lit = [sm.stateAt(10 + o).targetLit for o in (0.5, 1.2, 2.0, 3.0, 4.0, 4.7, 5.5)]
    assert lit == [False, True, True, True, True, False, False]


def test_config_validation(config):
    assert validateCenterOutConfig(dict(config, source="decoded"))[0] is None
    assert validateCenterOutConfig(dict(config, holdTolerance=0.1))[0] is None
    assert validateCenterOutConfig(dict(config, foo=1))[0] is None
    bad = dict(config, phases_ms={**config["phases_ms"], "cue": 0})
    assert validateCenterOutConfig(bad)[0] is None
    assert validateCenterOutConfig(dict(config))[0] is not None
