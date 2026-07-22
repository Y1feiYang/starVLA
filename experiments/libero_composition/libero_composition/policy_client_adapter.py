from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


def libero_action_chunk(actions: Any, *, n_action_steps: int) -> deque[dict[str, np.ndarray]]:
    """Validate StarVLA's (B,T,7) output and convert it to LIBERO actions."""
    array = np.asarray(actions, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != 1 or array.shape[2] != 7:
        raise ValueError(f"Expected action shape (1,T,7), got {array.shape}")
    if array.shape[1] < n_action_steps:
        raise ValueError(
            f"Policy horizon {array.shape[1]} is shorter than n_action_steps={n_action_steps}"
        )
    if not np.isfinite(array).all():
        raise ValueError("Policy returned NaN or Inf actions")
    result: deque[dict[str, np.ndarray]] = deque()
    for step in range(n_action_steps):
        action = array[0, step].copy()
        # StarVLA predicts open_gripper in [0,1]; LIBERO uses -1=open, +1=close.
        action[6] = 1.0 - 2.0 * float(action[6] > 0.5)
        result.append({"action": action})
    return result


class PolicyClientAdapter:
    """Thin StarVLA websocket adapter; all scientific state stays in evaluator.py."""

    def __init__(self, host: str, port: int, n_action_steps: int):
        from deployment.model_server.tools.websocket_policy_client import (
            WebsocketClientPolicy,
        )

        self.client = WebsocketClientPolicy(host=host, port=port)
        self.n_action_steps = n_action_steps
        self.metadata = self.client.get_server_metadata()
        horizon = int(self.metadata["action_chunk_size"])
        if horizon < n_action_steps:
            raise ValueError(
                f"Server action horizon {horizon} is shorter than {n_action_steps}"
            )
        keys = list(self.metadata.get("available_unnorm_keys", []))
        self.unnorm_key = self.metadata.get("default_unnorm_key")
        if self.unnorm_key is None and len(keys) == 1:
            self.unnorm_key = keys[0]
        self._episode_seed = 0
        self._request_index = 0

    def ping(self) -> bool:
        # Successful construction includes websocket connection and metadata handshake.
        return True

    def reset(self, seed: int) -> None:
        # The StarVLA server is frame-local/stateless for this checkpoint. The
        # evaluator owns and clears the action queue at episode/stage boundaries.
        self._episode_seed = int(seed)
        self._request_index = 0

    def request(
        self, observation: dict[str, Any], instruction: str
    ) -> tuple[deque[dict[str, np.ndarray]], dict[str, Any]]:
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
            "seed": self._episode_seed + self._request_index,
        }
        self._request_index += 1
        response = self.client.predict_action(query)
        try:
            actions = response["data"]["actions"]
        except KeyError as error:
            raise KeyError(f"StarVLA response has no data.actions: {response}") from error
        return libero_action_chunk(actions, n_action_steps=self.n_action_steps), {
            "server_metadata": self.metadata
        }
