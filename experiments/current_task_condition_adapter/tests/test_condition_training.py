import pytest
import torch

from starVLA.training.current_task_condition import (
    masked_mean_norm,
    pack_masked_sequence,
    pooled_condition_loss,
    tokenwise_condition_loss,
)


def test_pack_masked_sequence_preserves_order_padding_and_gradient():
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    hidden.requires_grad_(True)
    mask = torch.tensor(
        [[1, 0, 1, 0], [0, 1, 1, 1]],
        dtype=torch.bool,
    )
    packed, packed_mask = pack_masked_sequence(hidden, mask)
    assert packed.shape == (2, 3, 3)
    assert packed_mask.tolist() == [[True, True, False], [True, True, True]]
    torch.testing.assert_close(packed[0, :2], hidden[0, [0, 2]])
    assert torch.equal(packed[0, 2], torch.zeros(3))
    packed[packed_mask].sum().backward()
    assert torch.equal(hidden.grad.ne(0).any(dim=-1), mask)


def test_tokenwise_loss_requires_identical_token_ids_and_detaches_teacher():
    student = torch.randn(2, 3, 5, requires_grad=True)
    teacher = student.detach().clone().requires_grad_(True)
    mask = torch.tensor(
        [[1, 1, 0], [1, 1, 1]],
        dtype=torch.bool,
    )
    token_ids = torch.tensor([[2, 3, 0], [4, 5, 6]])
    loss = tokenwise_condition_loss(
        student,
        teacher,
        mask,
        student_token_ids=token_ids,
        teacher_token_ids=token_ids.clone(),
    )
    assert abs(loss.item()) < 1e-6
    loss.backward()
    assert student.grad is not None
    assert teacher.grad is None

    changed = token_ids.clone()
    changed[1, 1] = 99
    with pytest.raises(ValueError, match="identical token IDs"):
        tokenwise_condition_loss(
            student.detach(),
            teacher.detach(),
            mask,
            student_token_ids=token_ids,
            teacher_token_ids=changed,
        )


def test_pooled_loss_supports_different_token_counts_and_checks_dimension():
    base = torch.randn(2, 1, 7)
    student = base.repeat(1, 3, 1).requires_grad_(True)
    teacher = base.repeat(1, 5, 1).requires_grad_(True)
    student_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    teacher_mask = torch.tensor(
        [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]],
        dtype=torch.bool,
    )
    loss = pooled_condition_loss(
        student,
        student_mask,
        teacher,
        teacher_mask,
    )
    assert abs(loss.item()) < 1e-6
    loss.backward()
    assert student.grad is not None
    assert teacher.grad is None

    with pytest.raises(ValueError, match="hidden dimensions"):
        pooled_condition_loss(
            student.detach(),
            student_mask,
            torch.randn(2, 5, 8),
            teacher_mask,
        )


def test_masked_mean_norm_and_empty_masks():
    hidden = torch.tensor([[[3.0, 4.0], [0.0, 2.0]]])
    assert masked_mean_norm(
        hidden,
        torch.tensor([[True, True]]),
    ).tolist() == [3.5]
    with pytest.raises(ValueError, match="at least one"):
        pack_masked_sequence(hidden, torch.zeros(1, 2, dtype=torch.bool))
