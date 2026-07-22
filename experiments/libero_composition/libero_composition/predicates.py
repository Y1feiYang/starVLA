from __future__ import annotations

from typing import Any, Protocol

from .config import PredicateConfig


class LiberoPredicateEnv(Protocol):
    def _eval_predicate(self, state: list[str]) -> bool: ...


def _problem_env(env: Any) -> LiberoPredicateEnv:
    target = getattr(env, "env", env)
    if not hasattr(target, "_eval_predicate"):
        raise TypeError(f"LIBERO problem env does not expose _eval_predicate: {type(env)}")
    return target


def evaluate_predicate(env: LiberoPredicateEnv, spec: PredicateConfig) -> bool:
    return bool(_problem_env(env)._eval_predicate(spec.as_libero_state()))


def evaluate_goal(env: LiberoPredicateEnv, goal: tuple[PredicateConfig, ...]) -> bool:
    return all(evaluate_predicate(env, spec) for spec in goal)
