from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import yaml


LONG_TASK = (
    "<LONG_TASK>\n"
    "Task 1: Put the bowl on the plate.\n"
    "Task 2: Turn on the stove.\n"
    "</LONG_TASK>"
)
REVERSED_LONG_TASK = (
    "<LONG_TASK>\n"
    "Task 1: Turn on the stove.\n"
    "Task 2: Put the bowl on the plate.\n"
    "</LONG_TASK>"
)
CURRENT_TASK_8 = "Put the bowl on the plate."
CURRENT_TASK_7 = "Turn on the stove."


def structured_prompt(current_task: str, long_task: str = LONG_TASK) -> str:
    return (
        f"{long_task}\n\n"
        "<CURRENT_TASK>\n"
        f"{current_task}\n"
        "</CURRENT_TASK>"
    )


def current_first_prompt(current_task: str) -> str:
    return (
        "<CURRENT_TASK>\n"
        f"{current_task}\n"
        "</CURRENT_TASK>\n\n"
        f"{LONG_TASK}"
    )


@dataclass(frozen=True)
class Condition:
    name: str
    group: str
    task: str
    prompt_format: str
    routing_mode: str

    def prompt(self, phase: str | None = None) -> str:
        current = CURRENT_TASK_8 if (phase or self.task) == "task8" else CURRENT_TASK_7
        if self.prompt_format == "short":
            return current
        if self.prompt_format == "structured_current_first":
            return current_first_prompt(current)
        long_task = REVERSED_LONG_TASK if self.prompt_format == "structured_reversed" else LONG_TASK
        return structured_prompt(current, long_task)


CONDITIONS = {
    condition.name: condition
    for condition in (
        Condition("A_task8", "A", "task8", "short", "full"),
        Condition("A_task7", "A", "task7", "short", "full"),
        Condition("B_task8", "B", "task8", "structured", "full"),
        Condition("B_task7", "B", "task7", "structured", "full"),
        Condition("B_composite", "B", "composite", "structured", "full"),
        Condition("B_reverse_task8", "B_reverse", "task8", "structured_reversed", "full"),
        Condition("B_reverse_task7", "B_reverse", "task7", "structured_reversed", "full"),
        Condition("B_current_first_task8", "B_current_first", "task8", "structured_current_first", "full"),
        Condition("B_current_first_task7", "B_current_first", "task7", "structured_current_first", "full"),
        Condition("C_task8", "C", "task8", "structured", "vision_current"),
        Condition("C_task7", "C", "task7", "structured", "vision_current"),
        Condition("C_composite", "C", "composite", "structured", "vision_current"),
        Condition("C_current_first_task8", "C_current_first", "task8", "structured_current_first", "vision_current"),
        Condition("C_current_first_task7", "C_current_first", "task7", "structured_current_first", "vision_current"),
    )
}


def _yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def _path(value: Any) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


@dataclass(frozen=True)
class PathConfig:
    starvla_root: Path
    libero_root: Path
    checkpoint_path: Path
    bddl_file: Path
    init_states_root: Path
    output_root: Path
    libero_config_path: Path
    evaluator_python: Path
    server_python: Path

    @classmethod
    def load(cls, path: str | Path) -> "PathConfig":
        raw = _yaml(path)
        missing = [name for name in cls.__annotations__ if name not in raw]
        if missing:
            raise ValueError(f"Missing path keys: {missing}")
        return cls(**{name: _path(raw[name]) for name in cls.__annotations__})

    def validate(self) -> None:
        directories = (
            "starvla_root",
            "libero_root",
            "init_states_root",
            "libero_config_path",
        )
        for name in directories:
            if not getattr(self, name).is_dir():
                raise FileNotFoundError(f"{name} does not exist: {getattr(self, name)}")
        self.output_root.mkdir(parents=True, exist_ok=True)
        for name in ("checkpoint_path", "bddl_file", "evaluator_python", "server_python"):
            if not getattr(self, name).is_file():
                raise FileNotFoundError(f"{name} does not exist: {getattr(self, name)}")


@dataclass(frozen=True)
class EvalConfig:
    single_task_horizon: int
    composite_horizon: int
    n_action_steps: int
    hold_steps: int
    initial_state_count: int
    seed: int
    video_fps: int
    video_stride: int
    server_host: str
    server_port: int

    @classmethod
    def load(cls, path: str | Path) -> "EvalConfig":
        raw = _yaml(path)
        config = cls(**{name: raw[name] for name in cls.__annotations__})
        for name in (
            "single_task_horizon",
            "composite_horizon",
            "n_action_steps",
            "hold_steps",
            "initial_state_count",
            "video_fps",
            "video_stride",
        ):
            if getattr(config, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if config.composite_horizon != 2 * config.single_task_horizon:
            raise ValueError("composite_horizon must equal 2 * single_task_horizon")
        if config.initial_state_count < 20:
            raise ValueError("Formal protocol requires at least 20 initial states")
        return config
