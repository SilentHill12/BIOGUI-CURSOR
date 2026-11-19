"""Random pursuit (pursuit.py): config, target draws, and the reach-hold-click loop."""

import json
import math
import random

import pytest

from biogui.modules.center_out.config import validateCenterOutConfig
from biogui.modules.center_out.pursuit import (
    PURSUIT_TARGET,
    PursuitSchedule,
    PursuitStateMachine,
    drawTarget,
)
from biogui.modules.center_out.session_log import SessionLogger
from biogui.modules.center_out.state_machine import CLENCH, HOLD_TARGET, MOVE_OUT, START_TRIGGER, trialTrigger

BASE = {
    "task": "random_pursuit", "nTrials": 5, "radius": 0.7, "targetSize": 0.12, "cursorSize": 0.06,
    "phases_ms": {"holdTarget": 500, "clench": 3000}, "rest_ms": 0, "start_ms": 10000, "seed": 3,
    "source": "decoded", "holdTolerance": 0.12, "reachTimeout_ms": 8000,
    "decoder": {"path": "models/x.pt", "gain": 1.0, "deadZone": 0.1, "smoothing": 1},
}


@pytest.fixture
def config():
    out, err = validateCenterOutConfig(dict(BASE))
    assert err == ""
    return out


def run(sm, cursorFor, clickFor=lambda state, t: False, tEnd=120.0, dt=0.01):
    """Drive the state machine; cursorFor(state, cursor) gives the next cursor."""
    cursor, state, t = (0.0, 0.0), None, 0.0
    states = []
    while t < tEnd:
        state = sm.update(t, cursor)
        states.append((t, state))
        if state.kind == "done":
            break
        if state.recenter:
            cursor = (0.0, 0.0)
        if clickFor(state, t):
            sm.click()
        cursor = cursorFor(state, cursor)
        t += dt
    return states


def onTarget(state, cursor):
    return (state.target_x, state.target_y) if state.kind == "trial" else cursor


def test_valid_config_and_defaults(config):
    assert config["minDistance"] == 0.3
    assert config["finetune"] is None


@pytest.mark.parametrize("over, msg", [
    ({"source": "scripted"}, "closed loop only"),
    ({"phases_ms": {"holdTarget": 500}}, "phases_ms"),
    ({"nTargets": 8}, "unknown keys"),
    ({"minDistance": 2.0}, "minDistance"),
    ({"radius": 0.95}, "workspace"),
    ({"start_ms": 2000}, "start_ms"),
])
def test_bad_configs_are_refused(over, msg):
    out, err = validateCenterOutConfig({**BASE, **over})
    assert out is None and msg in err


def test_targets_are_in_the_disc_and_far_enough_from_the_cursor():
    rng = random.Random(0)
    cursor = (0.5, 0.0)
    for _ in range(500):
        x, y = drawTarget(rng, 0.7, cursor, 0.4)
        assert math.hypot(x, y) <= 0.7 + 1e-12
        assert math.hypot(x - cursor[0], y - cursor[1]) >= 0.4


def test_same_seed_same_targets(config):
    a = run(PursuitStateMachine(config, PursuitSchedule(5, 7)), onTarget, lambda s, t: s.phase == CLENCH)
    b = run(PursuitStateMachine(config, PursuitSchedule(5, 7)), onTarget, lambda s, t: s.phase == CLENCH)
    pa = [(s.target_x, s.target_y) for _, s in a if s.kind == "trial"]
    pb = [(s.target_x, s.target_y) for _, s in b if s.kind == "trial"]
    assert pa == pb


def test_reach_hold_click_goes_straight_to_the_next_target(config):
    sm = PursuitStateMachine(config, PursuitSchedule(5, 1))
    states = run(sm, onTarget, lambda s, t: s.phase == CLENCH)
    assert states[-1][1].kind == "done"
    assert sm.hits == 5 and [r["outcome"] for r in sm.results] == ["hit"] * 5
    # phases per trial: move out, hold, clench; no centre, no return, no rest
    phases = [(seg.trial, seg.phase) for seg in sm.segments if seg.kind == "trial"]
    assert phases == [(k, p) for k in range(1, 6) for p in (MOVE_OUT, HOLD_TARGET, CLENCH)]
    assert not [seg for seg in sm.segments if seg.kind == "rest"]
    # each reach starts where the previous target was
    for prev, cur in zip(sm.results, sm.results[1:]):
        assert (cur["start_x"], cur["start_y"]) == (prev["target_x"], prev["target_y"])
        assert cur["distance"] >= config["minDistance"]
    assert sm.results[0]["start_x"] == 0.0 and sm.results[0]["start_y"] == 0.0
    seg = next(s for s in sm.segments if s.kind == "trial")
    assert seg.target == PURSUIT_TARGET and seg.trigger == trialTrigger(1, 0, MOVE_OUT)
    assert sm.segments[0].trigger == START_TRIGGER


def test_cursor_is_live_only_while_reaching_and_holding(config):
    sm = PursuitStateMachine(config, PursuitSchedule(2, 1))
    for _, s in run(sm, onTarget, lambda s, t: s.phase == CLENCH):
        if s.kind == "trial":
            assert s.cursorLive == (s.phase in (MOVE_OUT, HOLD_TARGET))
            assert s.targetLit and s.returns is None


def test_click_before_the_clench_cue_does_not_count(config):
    sm = PursuitStateMachine(config, PursuitSchedule(1, 1))
    run(sm, onTarget, lambda s, t: s.phase == HOLD_TARGET)  # clicks while holding only
    assert [r["outcome"] for r in sm.results] == ["no_click"]
    assert sm.hits == 0 and sm.results[0]["target_hit"]


def test_leaving_the_target_during_the_hold_goes_back_to_the_reach(config):
    sm = PursuitStateMachine(config, PursuitSchedule(1, 1))
    left = {"done": False}

    def cursorFor(state, cursor):
        if state.phase == HOLD_TARGET and not left["done"]:
            left["done"] = True
            return (state.target_x + 0.5, state.target_y)
        return onTarget(state, cursor)

    run(sm, cursorFor, lambda s, t: s.phase == CLENCH)
    phases = [seg.phase for seg in sm.segments if seg.kind == "trial"]
    assert phases == [MOVE_OUT, HOLD_TARGET, MOVE_OUT, HOLD_TARGET, CLENCH]
    assert sm.results[0]["outcome"] == "hit"


def test_cursor_that_never_moves_times_out_and_the_next_target_appears(config):
    sm = PursuitStateMachine(config, PursuitSchedule(2, 1))
    run(sm, lambda s, c: c)
    assert [r["outcome"] for r in sm.results] == ["timeout_reach"] * 2
    assert sm.results[0]["reach_ms"] is None


def test_rest_between_targets_keeps_the_cursor(config):
    sm = PursuitStateMachine({**config, "rest_ms": 1000}, PursuitSchedule(2, 1))
    states = run(sm, onTarget, lambda s, t: s.phase == CLENCH)
    rests = [s for _, s in states if s.kind == "rest"]
    assert rests and not any(s.cursorLive or s.recenter for s in rests)
    assert (sm.results[1]["start_x"], sm.results[1]["start_y"]) == (sm.results[0]["target_x"], sm.results[0]["target_y"])


def test_session_file_has_target_positions(config, tmp_path):
    sched = PursuitSchedule(2, 1)
    sm = PursuitStateMachine(config, sched)
    logger = SessionLogger(str(tmp_path / "cursor_log_x.csv"), str(tmp_path / "s.json"), config, sched, sm)
    logger.begin(0.0, 0.0)
    for t, s in run(sm, onTarget, lambda s, t: s.phase == CLENCH):
        if s.kind != "done":
            logger.logFrame(t, t * 1000, s, (0.0, 0.0), "decoded")
    logger.close("completed")
    js = json.loads((tmp_path / "s.json").read_text())
    assert [r["outcome"] for r in js["trials"]] == ["hit", "hit"]
    assert all("target_x" in r and "target_y" in r for r in js["trials"])
    assert js["seed"] == 1 and js["targetPositions"] == {}


def test_score_pursuit_on_a_simulated_session(config, tmp_path, capsys, monkeypatch):
    """A cursor moving straight at 1 unit/s: path efficiency 1, all hits, no false clicks."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tools"))
    import score_pursuit

    sched = PursuitSchedule(4, 2)
    sm = PursuitStateMachine(config, sched)
    logger = SessionLogger(str(tmp_path / "cursor_log_x.csv"), str(tmp_path / "cursor_session_x.json"), config,
                           sched, sm)
    logger.begin(0.0, 0.0)
    cursor, t, dt = (0.0, 0.0), 0.0, 0.01
    while t < 200:
        s = sm.update(t, cursor)
        if s.kind == "done":
            break
        logger.logFrame(t, t * 1000, s, cursor, "decoded")
        if s.phase == CLENCH:
            sm.click()
        if s.cursorLive:
            dx, dy = s.target_x - cursor[0], s.target_y - cursor[1]
            d = math.hypot(dx, dy)
            step = min(d, 1.0 * dt)
            cursor = (cursor[0] + dx / d * step, cursor[1] + dy / d * step) if d > 0 else cursor
        t += dt
    logger.close("completed")

    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score_pursuit.py", str(tmp_path), "--json", str(out)])
    score_pursuit.main()
    res = json.loads(out.read_text())
    assert res["summary"]["hits"] == 4 and res["summary"]["false_clicks"] == 0
    for tr in res["trials"]:
        assert tr["path_efficiency"] == pytest.approx(1.0, abs=0.03)
        assert tr["reach_ms"] == pytest.approx((tr["distance"] - config["holdTolerance"]) * 1000, abs=30)
    assert "hits 4/4" in capsys.readouterr().out
