from __future__ import annotations

from dataclasses import dataclass

from experiments.long_task_condition_routing_v1.long_task_condition_routing.config import (
    EvalConfig,
    PathConfig,
)


LONG_TASK = (
    "<LONG_TASK>\n"
    "Task 1: Put the bowl on the plate.\n"
    "Task 2: Turn on the stove.\n"
    "</LONG_TASK>"
)
TASK_INSTRUCTIONS = {
    "task8": "Put the bowl on the plate.",
    "task7": "Turn on the stove.",
}


def structured_prompt(task: str) -> str:
    return (
        f"{LONG_TASK}\n\n"
        "<CURRENT_TASK>\n"
        f"{TASK_INSTRUCTIONS[task]}\n"
        "</CURRENT_TASK>"
    )


@dataclass(frozen=True)
class AblationCondition:
    name: str
    variant: str
    task: str
    routing_mode: str
    include_current_end_marker: bool

    @property
    def prompt(self) -> str:
        return structured_prompt(self.task)

    @property
    def teacher_prompt(self) -> str:
        return TASK_INSTRUCTIONS[self.task]


CONDITIONS = {
    condition.name: condition
    for variant, mode, include_end in (
        ("C1", "vision_current_compact", False),
        ("C2", "vision_current_compact", True),
        ("C3", "vision_current_masked", False),
        ("C4", "vision_current_masked", True),
    )
    for task in ("task8", "task7")
    for condition in (
        AblationCondition(
            name=f"{variant}_{task}",
            variant=variant,
            task=task,
            routing_mode=mode,
            include_current_end_marker=include_end,
        ),
    )
}
