from experiments.libero_composition.libero_composition.stage_tracker import Stage, StageTracker


def test_b_before_a_is_not_success() -> None:
    tracker = StageTracker()
    event = tracker.update(task_a_true=False, task_b_true=True, step=1)
    assert event.order_violation_now
    assert tracker.order_violation
    assert tracker.stage is Stage.A
    assert not tracker.composite_success


def test_hold_steps_and_strict_sequence() -> None:
    tracker = StageTracker(hold_steps=2)
    tracker.update(task_a_true=True, task_b_true=False, step=4)
    event = tracker.update(task_a_true=True, task_b_true=True, step=5)
    assert event.task_a_completed_now
    assert tracker.stage is Stage.B
    assert not tracker.task_b_success
    tracker.update(task_a_true=True, task_b_true=True, step=6)
    event = tracker.update(task_a_true=True, task_b_true=True, step=7)
    assert event.task_b_completed_now
    assert tracker.task_a_finish_step == 5
    assert tracker.task_b_finish_step == 7
    assert tracker.composite_success
