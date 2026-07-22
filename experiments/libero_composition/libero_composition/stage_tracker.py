from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Stage(str, Enum):
    A = "A"
    B = "B"
    COMPLETE = "complete"


@dataclass(frozen=True)
class StageEvent:
    stage_before: Stage
    stage_after: Stage
    task_a_completed_now: bool
    task_b_completed_now: bool
    order_violation_now: bool


class StageTracker:
    def __init__(self, hold_steps: int = 1):
        if hold_steps <= 0:
            raise ValueError("hold_steps must be positive")
        self.hold_steps = hold_steps
        self.stage = Stage.A
        self.task_a_success = False
        self.task_b_success = False
        self.task_a_finish_step: int | None = None
        self.task_b_finish_step: int | None = None
        self.order_violation = False
        self._a_hold = 0
        self._b_hold = 0

    @property
    def composite_success(self) -> bool:
        return self.stage is Stage.COMPLETE

    def update(self, *, task_a_true: bool, task_b_true: bool, step: int) -> StageEvent:
        stage_before = self.stage
        a_completed_now = False
        b_completed_now = False
        violation_now = False

        if self.stage is Stage.A:
            if task_b_true and not task_a_true:
                violation_now = True
                self.order_violation = True
            self._a_hold = self._a_hold + 1 if task_a_true else 0
            if self._a_hold >= self.hold_steps:
                self.task_a_success = True
                self.task_a_finish_step = step
                self.stage = Stage.B
                a_completed_now = True

        # Do not let B complete on the exact sample that first completed A.
        if self.stage is Stage.B and not a_completed_now:
            self._b_hold = self._b_hold + 1 if task_b_true else 0
            if self._b_hold >= self.hold_steps:
                self.task_b_success = True
                self.task_b_finish_step = step
                self.stage = Stage.COMPLETE
                b_completed_now = True

        return StageEvent(
            stage_before=stage_before,
            stage_after=self.stage,
            task_a_completed_now=a_completed_now,
            task_b_completed_now=b_completed_now,
            order_violation_now=violation_now,
        )
