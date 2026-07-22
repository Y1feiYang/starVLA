from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import yaml


CONDITIONS = (
    "single_a",
    "single_b",
    "composite_full",
    "oracle_switch",
    "single_b_from_a_state",
    "a_reprompt_from_a_state",
    "b_after_a_explicit",
    "b_after_a_generic_done",
    "b_after_a_object_cue",
    "b_after_a_explicit_robot_home",
    "b_after_last_task_robot_home",
    "b_after_object_cue_robot_home",
    "object_cue_only_robot_home",
    "cream_cheese_bowl_cue_robot_home",
    "wine_bottle_rack_cue_robot_home",
    "wine_bottle_rack_negation_then_stove_robot_home",
    "single_b_from_a_robot_home",
)

CONDITION_VIDEO_GROUPS = {
    "single_a": "C1",
    "single_b": "C2",
    "composite_full": "C3",
    "oracle_switch": "C4",
    "single_b_from_a_state": "C4",
    "a_reprompt_from_a_state": "C5",
    "b_after_a_explicit": "C6",
    "b_after_a_generic_done": "C6",
    "b_after_a_object_cue": "C6",
    "b_after_a_explicit_robot_home": "C7",
    "b_after_last_task_robot_home": "C7",
    "b_after_object_cue_robot_home": "C7",
    "object_cue_only_robot_home": "C7",
    "cream_cheese_bowl_cue_robot_home": "C7",
    "wine_bottle_rack_cue_robot_home": "C7",
    "wine_bottle_rack_negation_then_stove_robot_home": "C7",
    "single_b_from_a_robot_home": "C8",
}

if set(CONDITION_VIDEO_GROUPS) != set(CONDITIONS):
    raise RuntimeError("Every condition must have exactly one video group")


def condition_video_group(condition: str) -> str:
    try:
        return CONDITION_VIDEO_GROUPS[condition]
    except KeyError as error:
        raise ValueError(f"Unknown condition: {condition}") from error


def _load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    return value


def _path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(value))).resolve()


@dataclass(frozen=True)
class PathConfig:
    gr00t_root: Path
    libero_root: Path
    model_root: Path
    exp_root: Path
    output_root: Path
    libero_config_path: Path
    python: Path

    @classmethod
    def load(cls, path: str | Path) -> "PathConfig":
        raw = _load_yaml(path)
        missing = [name for name in cls.__annotations__ if name not in raw]
        if missing:
            raise ValueError(f"Missing path keys: {missing}")
        return cls(**{name: _path(str(raw[name])) for name in cls.__annotations__})

    def validate(self) -> None:
        for name in ("gr00t_root", "libero_root", "model_root", "exp_root"):
            value = getattr(self, name)
            if not value.is_dir():
                raise FileNotFoundError(f"{name} does not exist: {value}")
        if not self.python.is_file():
            raise FileNotFoundError(f"python does not exist: {self.python}")


@dataclass(frozen=True)
class EvalConfig:
    suite: str
    single_task_horizon: int
    n_action_steps: int
    hold_steps: int
    c1_final_hold_steps: int
    initial_state_count: int
    camera_height: int
    camera_width: int
    video_fps: int
    video_stride: int
    seed: int
    server_host: str
    server_port: int

    @classmethod
    def load(cls, path: str | Path) -> "EvalConfig":
        raw = _load_yaml(path)
        config = cls(**{name: raw[name] for name in cls.__annotations__})
        if config.suite != "libero_goal":
            raise ValueError("Phase 1 only permits suite=libero_goal")
        positive = (
            "single_task_horizon",
            "n_action_steps",
            "hold_steps",
            "c1_final_hold_steps",
            "initial_state_count",
            "camera_height",
            "camera_width",
            "video_fps",
            "video_stride",
        )
        for name in positive:
            if getattr(config, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if config.initial_state_count < 20:
            raise ValueError("Formal configuration requires at least 20 initial states")
        return config


@dataclass(frozen=True)
class PredicateConfig:
    predicate: str
    args: tuple[str, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PredicateConfig":
        if not isinstance(raw.get("predicate"), str):
            raise TypeError(
                f"predicate must be a quoted YAML string (for example, \"On\"): {raw}"
            )
        predicate = str(raw["predicate"]).strip()
        args = tuple(str(value).strip() for value in raw["args"])
        if not predicate or not args:
            raise ValueError(f"Invalid predicate config: {raw}")
        return cls(predicate=predicate, args=args)

    def as_libero_state(self) -> list[str]:
        return [self.predicate.lower(), *self.args]


@dataclass(frozen=True)
class PairConfig:
    pair_id: str
    task_a_id: int
    task_a_name: str
    task_a_instruction: str
    task_a_goal: tuple[PredicateConfig, ...]
    task_b_id: int
    task_b_name: str
    task_b_instruction: str
    task_b_after_a_instruction: str
    task_b_after_generic_done_instruction: str | None
    task_b_after_object_cue_instruction: str | None
    task_b_after_last_task_instruction: str | None
    task_b_object_cue_only_instruction: str | None
    task_b_cream_cheese_bowl_cue_instruction: str | None
    task_b_wine_bottle_rack_cue_instruction: str | None
    task_b_wine_bottle_rack_negation_stove_instruction: str | None
    task_b_goal: tuple[PredicateConfig, ...]
    composite_instruction: str
    obj_of_interest: tuple[str, ...]
    require_task_a_true_at_end: bool

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PairConfig":
        values = dict(raw)
        values.setdefault("task_b_after_generic_done_instruction", None)
        values.setdefault("task_b_after_object_cue_instruction", None)
        values.setdefault("task_b_after_last_task_instruction", None)
        values.setdefault("task_b_object_cue_only_instruction", None)
        values.setdefault("task_b_cream_cheese_bowl_cue_instruction", None)
        values.setdefault("task_b_wine_bottle_rack_cue_instruction", None)
        values.setdefault("task_b_wine_bottle_rack_negation_stove_instruction", None)
        values["task_a_goal"] = tuple(PredicateConfig.from_dict(x) for x in raw["task_a_goal"])
        values["task_b_goal"] = tuple(PredicateConfig.from_dict(x) for x in raw["task_b_goal"])
        values["obj_of_interest"] = tuple(str(x) for x in raw["obj_of_interest"])
        pair = cls(**values)
        pair.validate()
        return pair

    def validate(self) -> None:
        if not self.pair_id or not self.pair_id.replace("_", "").isalnum():
            raise ValueError(f"Invalid pair_id: {self.pair_id}")
        if self.task_a_id == 3 or self.task_b_id == 3:
            raise ValueError("Goal task 3 is forbidden as an MVP primitive")
        if self.task_a_id == self.task_b_id:
            raise ValueError(f"Pair must contain two distinct tasks: {self.pair_id}")
        if not self.task_a_goal or not self.task_b_goal:
            raise ValueError(f"Both tasks need predicates: {self.pair_id}")
        for name in (
            "task_b_after_generic_done_instruction",
            "task_b_after_object_cue_instruction",
            "task_b_after_last_task_instruction",
            "task_b_object_cue_only_instruction",
            "task_b_cream_cheese_bowl_cue_instruction",
            "task_b_wine_bottle_rack_cue_instruction",
            "task_b_wine_bottle_rack_negation_stove_instruction",
        ):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when configured")


def load_pairs(path: str | Path) -> tuple[str, dict[str, PairConfig]]:
    raw = _load_yaml(path)
    suite = str(raw.get("suite", ""))
    if suite != "libero_goal":
        raise ValueError("Phase 1 only permits libero_goal pairs")
    pairs = [PairConfig.from_dict(value) for value in raw.get("pairs", [])]
    by_id = {pair.pair_id: pair for pair in pairs}
    if len(by_id) != len(pairs):
        raise ValueError("pair_id values must be unique")
    return suite, by_id
