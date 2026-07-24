import pytest
import torch

from starVLA.model.modules.current_task_condition_adapter import (
    CurrentTaskConditionAdapter,
)
from starVLA.training.current_task_condition import (
    configure_adapter_only_training,
    report_trainable_parameters,
)


def test_zero_initialization_is_exact_identity_and_shape_is_preserved():
    adapter = CurrentTaskConditionAdapter(8, 3)
    hidden = torch.randn(2, 5, 8)
    mask = torch.tensor(
        [[0, 1, 1, 0, 0], [1, 0, 0, 0, 0]],
        dtype=torch.bool,
    )
    adapted = adapter(hidden, mask)
    torch.testing.assert_close(adapted, hidden, rtol=0, atol=0)
    assert adapted.shape == hidden.shape


def test_only_current_task_positions_change_after_nonzero_update():
    adapter = CurrentTaskConditionAdapter(6, 4)
    torch.nn.init.normal_(adapter.up.weight)
    hidden = torch.randn(2, 4, 6)
    mask = torch.tensor(
        [[1, 0, 1, 0], [0, 1, 0, 0]],
        dtype=torch.bool,
    )
    adapted = adapter(hidden, mask)
    assert torch.equal(adapted[~mask], hidden[~mask])
    assert torch.any(adapted[mask] != hidden[mask])


@pytest.mark.parametrize(
    "mask, message",
    [
        (torch.ones(2, 4, 1), "shape"),
        (torch.ones(2, 3), "does not match"),
        (torch.tensor([[0, 2, 0, 0], [1, 0, 0, 0]]), "0/1"),
        (torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]]), "at least one"),
    ],
)
def test_invalid_current_task_masks_are_rejected(mask, message):
    adapter = CurrentTaskConditionAdapter(6, 4)
    with pytest.raises(ValueError, match=message):
        adapter(torch.randn(2, 4, 6), mask)


def test_none_mask_is_the_same_object_even_when_adapter_exists():
    adapter = CurrentTaskConditionAdapter(6, 4)
    hidden = torch.randn(2, 4, 6)
    assert adapter(hidden, None) is hidden


def test_adapter_only_freezing_and_two_step_gradient_flow():
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm = torch.nn.Linear(5, 6)
            self.current_task_adapter = CurrentTaskConditionAdapter(6, 4)
            self.action_head = torch.nn.Linear(6, 2)

    model = TinyModel()
    configure_adapter_only_training(model)
    stats = report_trainable_parameters(model)
    assert stats["trainable_parameters"] == sum(
        parameter.numel()
        for parameter in model.current_task_adapter.parameters()
    )
    assert all(not parameter.requires_grad for parameter in model.vlm.parameters())
    assert all(
        not parameter.requires_grad for parameter in model.action_head.parameters()
    )

    optimizer = torch.optim.SGD(model.current_task_adapter.parameters(), lr=0.1)
    hidden = model.vlm(torch.randn(2, 3, 5)).detach()
    mask = torch.tensor([[1, 1, 0], [0, 1, 0]], dtype=torch.bool)
    teacher = torch.randn(2, 3, 6)
    teacher.requires_grad_(False)
    for _ in range(2):
        optimizer.zero_grad()
        adapted = model.current_task_adapter(hidden, mask)
        loss = (adapted[mask] - teacher[mask]).square().mean()
        loss.backward()
        optimizer.step()

    assert model.current_task_adapter.up.weight.grad is not None
    assert model.current_task_adapter.up.weight.grad.abs().sum() > 0
    assert model.current_task_adapter.down.weight.grad is not None
    assert model.current_task_adapter.down.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.vlm.parameters())
    assert all(
        parameter.grad is None for parameter in model.action_head.parameters()
    )
    assert teacher.grad is None


def test_adapter_dimension_and_configuration_validation():
    with pytest.raises(ValueError, match="hidden_dim"):
        CurrentTaskConditionAdapter(0, 4)
    with pytest.raises(ValueError, match="bottleneck_dim"):
        CurrentTaskConditionAdapter(6, 0)
    with pytest.raises(ValueError, match="dropout"):
        CurrentTaskConditionAdapter(6, 4, dropout=1.0)
    adapter = CurrentTaskConditionAdapter(2048, 256)
    assert adapter.hidden_dim == 2048
    assert adapter.bottleneck_dim == 256
    assert sum(parameter.numel() for parameter in adapter.parameters()) == 1_054_976
