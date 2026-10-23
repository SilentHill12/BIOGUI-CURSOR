from biogui.modules.center_out.schedule import TrialSchedule, targetPosition
from biogui.modules.center_out.state_machine import TaskStateMachine
from biogui.modules.center_out.widget import worldToScreen


def test_world_to_screen_y_up():
    cx, cy, half = 500.0, 400.0, 300.0
    # Target 3 (90 deg) is drawn above the centre: smaller pixel y
    sx, sy = worldToScreen(*targetPosition(3, 8, 0.7), cx, cy, half)
    assert sy < cy and sx == cx
    # Target 7 (270 deg) below, target 1 (0 deg) to the right
    assert worldToScreen(*targetPosition(7, 8, 0.7), cx, cy, half)[1] > cy
    assert worldToScreen(*targetPosition(1, 8, 0.7), cx, cy, half)[0] > cx


def test_widget_draws_target_3_above_centre(qapp, config):
    from PySide6.QtGui import QColor

    from biogui.modules.center_out.widget import TARGET_LIT, CenterOutWidget

    sm = TaskStateMachine(config, TrialSchedule(64, 8, config["seed"]))
    w = CenterOutWidget(config, sm.targetPositions)
    w.resize(800, 600)
    # A moment when target 3 is lit (cue phase)
    t = next(10 + i * 7 + 1.2 for i, k in enumerate(sm.schedule.targets) if k == 3)
    state = sm.stateAt(t)
    assert state.target == 3 and state.targetLit
    w.setFrame(state, (0.0, 0.0))
    img = w.grab().toImage()
    cx, cy, half = w.area()
    above = QColor(img.pixel(int(cx), int(cy - 0.7 * half)))
    below = QColor(img.pixel(int(cx), int(cy + 0.7 * half)))
    assert above.name() == TARGET_LIT.name()
    assert below.name() != TARGET_LIT.name()
