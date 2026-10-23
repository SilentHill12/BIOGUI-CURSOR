from collections import Counter

import pytest

from biogui.modules.center_out.schedule import TrialSchedule, targetPosition


@pytest.mark.parametrize("seed", range(200))
def test_counts_blocks_and_no_repeats(seed):
    sched = TrialSchedule(64, 8, seed)
    assert len(sched.targets) == 64
    assert Counter(sched.targets) == {k: 8 for k in range(1, 9)}
    for b in range(8):
        assert sorted(sched.targets[8 * b : 8 * b + 8]) == list(range(1, 9))
    assert all(a != b for a, b in zip(sched.targets, sched.targets[1:]))


def test_same_seed_same_order():
    assert TrialSchedule(64, 8, 7).targets == TrialSchedule(64, 8, 7).targets
    assert TrialSchedule(64, 8, 7).targets != TrialSchedule(64, 8, 8).targets


def test_seed_drawn_and_reproducible():
    sched = TrialSchedule(64, 8, None)
    assert isinstance(sched.seed, int)
    assert TrialSchedule(64, 8, sched.seed).targets == sched.targets


def test_partial_last_block():
    sched = TrialSchedule(60, 8, 3)
    assert len(sched.targets) == 60
    assert len(set(sched.targets[56:])) == 4
    assert all(a != b for a, b in zip(sched.targets, sched.targets[1:]))


def test_target_positions():
    assert targetPosition(1, 8, 0.7) == pytest.approx((0.7, 0.0))
    assert targetPosition(3, 8, 0.7) == pytest.approx((0.0, 0.7))  # 90 deg, up
    assert targetPosition(5, 8, 0.7) == pytest.approx((-0.7, 0.0))
    assert targetPosition(7, 8, 0.7) == pytest.approx((0.0, -0.7))
    x, y = targetPosition(2, 8, 0.7)
    assert x == pytest.approx(y) and x > 0
