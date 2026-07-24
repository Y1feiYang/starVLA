import json
from pathlib import Path

import pytest
import torch

from starVLA.model.modules.current_task_condition_adapter import (
    CurrentTaskConditionAdapter,
)


CACHE_DIR = Path(
    "outputs/long_task_current_condition_generalization/cache_full"
)


@pytest.mark.skipif(
    not (CACHE_DIR / "_SUCCESS").exists(),
    reason="full Teacher cache is not available",
)
def test_real_teacher_cache_matches_adapter_and_action_head_space():
    manifest = json.loads(
        (CACHE_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["metadata"]["condition_dim"] == 2048
    assert manifest["metadata"]["projected"] is False
    first_shard = CACHE_DIR / manifest["shards"][0]["path"]
    teacher = torch.load(
        first_shard,
        map_location="cpu",
        weights_only=False,
    )["records"][0]["condition"]
    adapter = CurrentTaskConditionAdapter(
        hidden_dim=manifest["metadata"]["condition_dim"],
        bottleneck_dim=256,
    ).to(dtype=teacher.dtype)
    adapted = adapter(
        teacher.unsqueeze(0),
        torch.ones(1, teacher.shape[0], dtype=torch.bool),
    )
    assert teacher.shape[-1] == adapted.shape[-1] == adapter.hidden_dim == 2048
    assert adapted.shape == teacher.unsqueeze(0).shape
