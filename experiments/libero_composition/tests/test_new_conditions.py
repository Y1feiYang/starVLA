from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np

from experiments.libero_composition.libero_composition import evaluator


class FakeEnv:
    def __init__(self, a_values: list[bool], b_values: list[bool]):
        self.a_values = a_values
        self.b_values = b_values
        self.step_id = 0
        self.a = True
        self.b = False
        self.raw_env = self

    @staticmethod
    def _observation(x: float = 0.0) -> dict:
        return {
            "state.x": [x],
            "state.y": [0.0],
            "state.z": [0.0],
        }

    def reset_with_state(self, state: np.ndarray, *, seed: int) -> dict:
        return self._observation()

    def step(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        self.a = self.a_values[self.step_id]
        self.b = self.b_values[self.step_id]
        self.step_id += 1
        return self._observation(0.01 * self.step_id), 0.0, False, False, {}

    def close(self) -> None:
        pass


class FakePolicy:
    def __init__(self):
        self.instructions: list[str] = []
        self.seed: int | None = None

    def reset(self, seed: int) -> dict:
        self.seed = seed
        return {}

    def request(self, observation: dict, instruction: str) -> tuple[deque, dict]:
        self.instructions.append(instruction)
        return deque([{"action.x": np.zeros(1, dtype=np.float32)}]), {}


def _pair() -> SimpleNamespace:
    return SimpleNamespace(
        pair_id="p",
        task_a_instruction="Do A.",
        task_b_instruction="Do B.",
        task_b_after_a_instruction="A is already complete. Now do B.",
        task_b_after_generic_done_instruction="You finished. Now do B.",
        task_b_after_object_cue_instruction="objects. Now do B.",
        task_b_after_last_task_instruction="Last task done. Now do B.",
        task_b_object_cue_only_instruction="objects. ",
        task_b_cream_cheese_bowl_cue_instruction="other objects.",
        task_b_wine_bottle_rack_cue_instruction="wine objects.",
        task_b_wine_bottle_rack_negation_stove_instruction="not wine task; do B.",
        composite_instruction="First A, then B.",
        task_a_goal=object(),
        task_b_goal=object(),
        require_task_a_true_at_end=True,
    )


def _run(monkeypatch, tmp_path, condition: str, a_values: list[bool], b_values: list[bool]):
    pair = _pair()
    fake_env = FakeEnv(a_values, b_values)
    policy = FakePolicy()
    monkeypatch.setattr(evaluator, "CompositeEnv", lambda *_: fake_env)
    monkeypatch.setattr(
        evaluator,
        "evaluate_goal",
        lambda raw_env, goal: raw_env.a if goal is pair.task_a_goal else raw_env.b,
    )
    result = evaluator.run_episode(
        run_id="r",
        run_dir=tmp_path,
        pair=pair,
        condition=condition,
        init_state_id=0,
        init_state=np.zeros(1),
        seed=0,
        bddl_file=tmp_path / "fake.bddl",
        config=SimpleNamespace(single_task_horizon=len(a_values), hold_steps=1, video_fps=20, video_stride=1),
        policy=policy,
        save_video=False,
        initial_state_source=tmp_path / "c1_final.npy",
    )
    return result, policy


def test_c5_requires_a_to_remain_true_for_the_whole_probe(monkeypatch, tmp_path) -> None:
    result, policy = _run(
        monkeypatch,
        tmp_path,
        "a_reprompt_from_a_state",
        [True, False, True],
        [False, False, False],
    )
    assert not result["task_a_success"]
    assert result["task_a_true_at_end"]
    assert result["task_a_first_false_step"] == 2
    assert result["task_a_true_fraction"] == 2 / 3
    assert result["eef_path_length"] > 0
    assert policy.instructions == ["Do A."] * 3


def test_c6_uses_explicit_prompt_and_strict_success(monkeypatch, tmp_path) -> None:
    result, policy = _run(
        monkeypatch,
        tmp_path,
        "b_after_a_explicit",
        [True, True, True],
        [False, True, True],
    )
    assert result["task_a_finish_step"] == 0
    assert result["task_b_finish_step"] == 2
    assert result["composite_success"]
    assert policy.instructions == ["A is already complete. Now do B."] * 2


def test_c4_1_uses_single_b_prompt_from_c1_final_state(monkeypatch, tmp_path) -> None:
    result, policy = _run(
        monkeypatch,
        tmp_path,
        "single_b_from_a_state",
        [True, True],
        [False, True],
    )
    assert result["task_a_finish_step"] == 0
    assert result["task_b_finish_step"] == 2
    assert result["composite_success"]
    assert policy.instructions == ["Do B."] * 2


def test_c6_1_uses_generic_done_prompt(monkeypatch, tmp_path) -> None:
    result, policy = _run(
        monkeypatch,
        tmp_path,
        "b_after_a_generic_done",
        [True, True],
        [False, True],
    )
    assert result["composite_success"]
    assert policy.instructions == ["You finished. Now do B."] * 2


def test_c6_2_uses_object_cue_prompt(monkeypatch, tmp_path) -> None:
    result, policy = _run(
        monkeypatch,
        tmp_path,
        "b_after_a_object_cue",
        [True, True],
        [False, True],
    )
    assert result["composite_success"]
    assert policy.instructions == ["objects. Now do B."] * 2


def test_c7_uses_c6_prompt_from_robot_home_state(monkeypatch, tmp_path) -> None:
    result, policy = _run(
        monkeypatch,
        tmp_path,
        "b_after_a_explicit_robot_home",
        [True, True],
        [False, True],
    )
    assert result["composite_success"]
    assert policy.instructions == ["A is already complete. Now do B."] * 2


def test_c8_uses_single_b_prompt_from_robot_home_state(monkeypatch, tmp_path) -> None:
    result, policy = _run(
        monkeypatch,
        tmp_path,
        "single_b_from_a_robot_home",
        [True, True],
        [False, True],
    )
    assert result["composite_success"]
    assert policy.instructions == ["Do B."] * 2


def test_c7_prompt_variants_from_robot_home_state(monkeypatch, tmp_path) -> None:
    cases = {
        "b_after_last_task_robot_home": "Last task done. Now do B.",
        "b_after_object_cue_robot_home": "objects. Now do B.",
        "object_cue_only_robot_home": "objects. ",
        "cream_cheese_bowl_cue_robot_home": "other objects.",
        "wine_bottle_rack_cue_robot_home": "wine objects.",
        "wine_bottle_rack_negation_then_stove_robot_home": "not wine task; do B.",
    }
    for condition, prompt in cases.items():
        result, policy = _run(
            monkeypatch,
            tmp_path,
            condition,
            [True, True],
            [False, True],
        )
        assert result["composite_success"]
        assert result["instruction_history"][0]["instruction"] == prompt
        assert policy.instructions == [prompt] * 2
