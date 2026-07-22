from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from experiments.libero_composition.libero_composition.policy_client_adapter import (
    libero_action_chunk,
)


class RoutingPolicyClient:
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

    def request(
        self,
        observation: dict[str, Any],
        instruction: str,
        routing_mode: str,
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
            "condition_routing_mode": routing_mode,
        }
        self._request_index += 1
        response = self.client.predict_action(query)
        if not response.get("ok", False):
            raise RuntimeError(f"StarVLA inference failed: {response.get('error')}")
        actions = response["data"]["actions"]
        return libero_action_chunk(actions, n_action_steps=self.n_action_steps), {
            "routing_mode": routing_mode,
            "server_metadata": self.metadata,
        }
