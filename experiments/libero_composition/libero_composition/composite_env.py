from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class CompositeEnv:
    """LIBERO environment adapter used by the model-independent evaluator."""

    def __init__(self, bddl_file: Path, instruction: str):
        from libero.libero.envs import OffScreenRenderEnv

        self._task_description = instruction
        self._env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file),
            camera_heights=256,
            camera_widths=256,
        )
        # The evaluator owns the 720/1440-step scientific budget.
        self._env.env.ignore_done = True

    @property
    def raw_env(self):
        return self._env

    def set_instruction(self, instruction: str) -> None:
        self._task_description = instruction

    @staticmethod
    def _process_observation(observation: dict[str, Any]) -> dict[str, Any]:
        # Match StarVLA's official LIBERO evaluation preprocessing exactly.
        agent = np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(
            observation["robot0_eye_in_hand_image"][::-1, ::-1]
        )
        if agent.shape != (256, 256, 3) or wrist.shape != (256, 256, 3):
            raise ValueError(
                f"Expected 256x256 RGB observations, got agent={agent.shape}, wrist={wrist.shape}"
            )
        eef = np.asarray(observation["robot0_eef_pos"], dtype=np.float32)
        return {
            "video.image": agent,
            "video.wrist_image": wrist,
            "state.x": eef[0:1],
            "state.y": eef[1:2],
            "state.z": eef[2:3],
        }

    def reset_with_state(self, state: np.ndarray, *, seed: int) -> dict[str, Any]:
        self._env.seed(seed)
        self._env.reset()
        observation = self._env.set_init_state(np.asarray(state))
        return self._process_observation(observation)

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        vector = np.asarray(action["action"], dtype=np.float32)
        if vector.shape != (7,) or not np.isfinite(vector).all():
            raise ValueError(f"Expected finite LIBERO action shape (7,), got {vector}")
        observation, reward, done, info = self._env.step(vector.tolist())
        return self._process_observation(observation), reward, done, False, info

    def simulator_state(self) -> np.ndarray:
        return self._env.env.sim.get_state().flatten().copy()

    def close(self) -> None:
        self._env.close()
