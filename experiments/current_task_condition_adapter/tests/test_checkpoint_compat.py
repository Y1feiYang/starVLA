from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf

from starVLA.model.checkpoint_compat import (
    load_state_dict_with_adapter_compat,
)
from starVLA.model.framework.VLM4A.QwenGR00T import QwenGR00TDefaultConfig
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.modules.current_task_condition_adapter import (
    CurrentTaskConditionAdapter,
)


class TinyCheckpointModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(3, 4)
        self.current_task_adapter = CurrentTaskConditionAdapter(4, 2)


def test_old_checkpoint_allows_only_missing_adapter_parameters():
    model = TinyCheckpointModel()
    old_state = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("current_task_adapter.")
    }
    incompatible = load_state_dict_with_adapter_compat(model, old_state)
    assert incompatible.missing_keys
    assert all(
        key.startswith("current_task_adapter.")
        for key in incompatible.missing_keys
    )

    missing_backbone = dict(old_state)
    missing_backbone.pop("backbone.bias")
    with pytest.raises(RuntimeError, match="Unexpected missing keys"):
        load_state_dict_with_adapter_compat(model, missing_backbone)

    partial_adapter = dict(model.state_dict())
    partial_adapter.pop("current_task_adapter.up.bias")
    with pytest.raises(RuntimeError, match="partial current-task Adapter"):
        load_state_dict_with_adapter_compat(model, partial_adapter)

    unexpected = dict(old_state, unrelated=torch.tensor(1.0))
    with pytest.raises(RuntimeError, match="Unexpected checkpoint keys"):
        load_state_dict_with_adapter_compat(model, unexpected)


def test_new_checkpoint_restores_adapter_and_config():
    source = TinyCheckpointModel()
    torch.nn.init.normal_(source.current_task_adapter.up.weight)
    target = TinyCheckpointModel()
    load_state_dict_with_adapter_compat(target, deepcopy(source.state_dict()))
    torch.testing.assert_close(
        target.current_task_adapter.up.weight,
        source.current_task_adapter.up.weight,
    )

    config = OmegaConf.create(
        {
            "framework": {
                "name": "QwenGR00T",
                "current_task_adapter": {
                    "enabled": True,
                    "bottleneck_dim": 128,
                    "dropout": 0.05,
                },
            }
        }
    )
    merged = merge_framework_config(QwenGR00TDefaultConfig, config)
    assert merged.framework.current_task_adapter.enabled is True
    assert merged.framework.current_task_adapter.bottleneck_dim == 128
    assert merged.framework.current_task_adapter.dropout == 0.05
