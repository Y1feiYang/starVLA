from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from experiments.libero_composition.libero_composition.policy_client_adapter import (
    libero_action_chunk,
)


def _action_metrics(student: np.ndarray, teacher: np.ndarray) -> dict[str, float]:
    student = np.asarray(student, dtype=np.float64)
    teacher = np.asarray(teacher, dtype=np.float64)
    if student.shape != teacher.shape:
        raise ValueError(
            f"Student/teacher action shapes differ: {student.shape} vs {teacher.shape}"
        )
    flat_student = student.reshape(-1)
    flat_teacher = teacher.reshape(-1)
    denominator = np.linalg.norm(flat_student) * np.linalg.norm(flat_teacher)
    cosine = float(np.dot(flat_student, flat_teacher) / denominator) if denominator else 0.0
    return {
        "action_chunk_mse": float(np.mean((student - teacher) ** 2)),
        "action_chunk_cosine_similarity": cosine,
        "first_action_mean_absolute_difference": float(
            np.mean(np.abs(student[0] - teacher[0]))
        ),
    }


class PairedRoutingPolicyClient:
    def __init__(self, host: str, port: int, n_action_steps: int):
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

        self.client = WebsocketClientPolicy(host=host, port=port)
        self.n_action_steps = n_action_steps
        self.metadata = self.client.get_server_metadata()
        horizon = int(self.metadata["action_chunk_size"])
        if horizon < n_action_steps:
            raise ValueError(f"Server horizon {horizon} is shorter than {n_action_steps}")
        keys = list(self.metadata.get("available_unnorm_keys", []))
        self.unnorm_key = self.metadata.get("default_unnorm_key")
        if self.unnorm_key is None and len(keys) == 1:
            self.unnorm_key = keys[0]
        self._episode_seed = 0
        self._request_index = 0

    def reset(self, seed: int) -> None:
        self._episode_seed = int(seed)
        self._request_index = 0

    def _query(
        self,
        observation: dict[str, Any],
        instruction: str,
        seed: int,
        **routing: Any,
    ) -> dict[str, Any]:
        query = {
            "examples": [
                {
                    "image": [
                        np.asarray(observation["video.image"], dtype=np.uint8),
                        np.asarray(observation["video.wrist_image"], dtype=np.uint8),
                    ],
                    "lang": instruction,
                }
            ],
            "unnorm_key": self.unnorm_key,
            "do_sample": False,
            "use_ddim": True,
            "num_ddim_steps": 10,
            "seed": seed,
            **routing,
        }
        response = self.client.predict_action(query)
        if not response.get("ok", False):
            raise RuntimeError(f"StarVLA inference failed: {response.get('error')}")
        return response["data"]

    def request(
        self,
        observation: dict[str, Any],
        instruction: str,
        teacher_instruction: str,
        routing_mode: str,
        include_current_end_marker: bool,
    ) -> tuple[deque[dict[str, np.ndarray]], dict[str, Any]]:
        request_index = self._request_index
        request_seed = self._episode_seed + request_index
        student = self._query(
            observation,
            instruction,
            request_seed,
            condition_routing_mode=routing_mode,
            condition_routing_include_current_end_marker=include_current_end_marker,
            return_condition_routing_diagnostics=True,
        )
        teacher = self._query(
            observation,
            teacher_instruction,
            request_seed,
            condition_routing_mode="full",
        )
        self._request_index += 1
        student_actions = np.asarray(student["actions"])[0]
        teacher_actions = np.asarray(teacher["actions"])[0]
        diagnostics = student.get("routing_diagnostics", [{}])[0]
        metrics = {
            "request_index": request_index,
            "request_seed": request_seed,
            **_action_metrics(student_actions, teacher_actions),
            **{key: int(value) for key, value in diagnostics.items()},
        }
        return (
            libero_action_chunk(student_actions[None], n_action_steps=self.n_action_steps),
            metrics,
        )
