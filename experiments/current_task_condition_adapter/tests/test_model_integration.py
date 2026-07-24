from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from starVLA.model.framework.VLM4A.QwenGR00T import Qwen_GR00T
from starVLA.model.modules.current_task_condition_adapter import (
    CurrentTaskConditionAdapter,
)


class CaptureActionHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = None
        self.mask = None

    def forward(
        self,
        condition,
        actions,
        state,
        *,
        encoder_attention_mask,
    ):
        self.condition = condition
        self.mask = encoder_attention_mask
        return condition.square().mean()


def make_model(*, enabled):
    model = Qwen_GR00T.__new__(Qwen_GR00T)
    torch.nn.Module.__init__(model)
    model.vlm_condition_hidden_dim = 6
    model.current_task_adapter_enabled = enabled
    model.current_task_adapter = CurrentTaskConditionAdapter(6, 3)
    model._current_task_adapter_debug_logged = False
    model.action_horizon = 2
    model.config = SimpleNamespace(
        framework=SimpleNamespace(
            action_model=SimpleNamespace(
                get=lambda key, default: 2
                if key == "repeated_diffusion_steps"
                else default
            )
        )
    )
    model.action_model = CaptureActionHead()
    hidden = torch.randn(2, 5, 6)
    valid = torch.tensor(
        [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]],
        dtype=torch.bool,
    )

    def encode(self, **kwargs):
        return {
            "hidden_states": hidden,
            "attention_mask": valid,
            "original_attention_mask": valid,
        }

    model.encode_action_condition = MethodType(encode, model)
    return model, hidden, valid


def examples():
    return [
        {
            "image": [],
            "lang": "task",
            "action": np.zeros((2, 2), dtype=np.float32),
        },
        {
            "image": [],
            "lang": "task",
            "action": np.zeros((2, 2), dtype=np.float32),
        },
    ]


def test_forward_disabled_is_identity_and_external_mask_reaches_action_head():
    model, hidden, valid = make_model(enabled=False)
    current = torch.tensor(
        [[0, 1, 1, 0, 0], [0, 0, 1, 0, 0]],
        dtype=torch.bool,
    )
    action = valid.clone()
    action[:, 0] = False
    output = model.forward(
        examples(),
        current_task_mask=current,
        action_condition_mask=action,
        return_condition_outputs=True,
    )
    assert output["raw_vlm_condition"] is hidden
    assert output["adapted_vlm_condition"] is hidden
    assert torch.equal(output["action_condition_mask"], action)
    assert model.action_model.condition.shape == (4, 5, 6)
    assert torch.equal(model.action_model.mask, action.repeat(2, 1))


def test_enabled_none_mask_and_zero_initialized_adapter_are_identity():
    model, hidden, _ = make_model(enabled=True)
    without_mask = model.forward(
        examples(),
        return_condition_outputs=True,
    )
    assert without_mask["adapted_vlm_condition"] is hidden

    current = torch.tensor(
        [[0, 1, 1, 0, 0], [0, 0, 1, 0, 0]],
        dtype=torch.bool,
    )
    with_mask = model.forward(
        examples(),
        current_task_mask=current,
        return_condition_outputs=True,
    )
    torch.testing.assert_close(
        with_mask["adapted_vlm_condition"],
        hidden,
        rtol=0,
        atol=0,
    )
    assert with_mask["adapted_vlm_condition"].shape == hidden.shape


def test_integration_changes_only_current_positions_and_preserves_grad():
    model, hidden, _ = make_model(enabled=True)
    torch.nn.init.normal_(model.current_task_adapter.up.weight)
    current = torch.tensor(
        [[0, 1, 1, 0, 0], [0, 0, 1, 0, 0]],
        dtype=torch.bool,
    )
    output = model.forward(
        examples(),
        current_task_mask=current,
        return_condition_outputs=True,
    )
    adapted = output["adapted_vlm_condition"]
    assert torch.equal(adapted[~current], hidden[~current])
    assert torch.any(adapted[current] != hidden[current])
    assert adapted.requires_grad
    output["action_loss"].backward()
    assert model.current_task_adapter.up.weight.grad is not None


def test_masks_cannot_select_padding_or_cross_compact_coordinates():
    model, hidden, valid = make_model(enabled=True)
    selects_padding = torch.tensor(
        [[0, 1, 0, 0, 1], [0, 0, 1, 0, 0]],
        dtype=torch.bool,
    )
    with pytest.raises(ValueError, match="padding"):
        model._prepare_action_head_condition(
            raw_vlm_condition=hidden,
            original_condition_mask=valid,
            valid_attention_mask=valid,
            current_task_mask=selects_padding,
            action_condition_mask=None,
            use_current_task_adapter=None,
            debug=False,
        )

    with pytest.raises(ValueError, match="uncompressed"):
        model._prepare_action_head_condition(
            raw_vlm_condition=hidden[:, :3],
            original_condition_mask=valid[:, :3],
            valid_attention_mask=valid,
            current_task_mask=torch.ones(2, 3, dtype=torch.bool),
            action_condition_mask=None,
            use_current_task_adapter=None,
            debug=False,
        )
