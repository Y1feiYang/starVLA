import numpy as np

from experiments.libero_composition.libero_composition.policy_client_adapter import (
    libero_action_chunk,
)


def test_action_chunk_is_limited_and_unbatched() -> None:
    actions = np.zeros((1, 16, 7), dtype=np.float32)
    actions[:, :, 6] = 1.0
    queue = libero_action_chunk(actions, n_action_steps=8)
    assert len(queue) == 8
    assert queue[0]["action"].shape == (7,)
    assert queue[0]["action"][6] == -1.0


def test_action_chunk_rejects_non_finite_values() -> None:
    actions = np.zeros((1, 8, 7), dtype=np.float32)
    actions[0, 0, 0] = np.nan
    with np.testing.assert_raises(ValueError):
        libero_action_chunk(actions, n_action_steps=8)
