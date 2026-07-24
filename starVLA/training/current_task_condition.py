"""Packing, losses and parameter controls for current-task alignment."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from starVLA.model.modules.current_task_condition_adapter import (
    normalize_sequence_mask,
)


def pack_masked_sequence(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack selected ``[B,S,D]`` positions into a padded dense batch."""
    if hidden_states.ndim != 3:
        raise ValueError(
            f"hidden_states must have shape [B,S,D], got {tuple(hidden_states.shape)}"
        )
    mask = normalize_sequence_mask(
        mask,
        sequence_shape=hidden_states.shape[:2],
        device=hidden_states.device,
        name="mask",
        require_non_empty=True,
    )
    selected = [
        hidden_states[index, mask[index]]
        for index in range(hidden_states.shape[0])
    ]
    lengths = [sequence.shape[0] for sequence in selected]
    max_length = max(lengths)
    packed = hidden_states.new_zeros(
        hidden_states.shape[0],
        max_length,
        hidden_states.shape[-1],
    )
    packed_mask = torch.zeros(
        hidden_states.shape[0],
        max_length,
        dtype=torch.bool,
        device=hidden_states.device,
    )
    for batch_index, sequence in enumerate(selected):
        length = sequence.shape[0]
        packed[batch_index, :length] = sequence
        packed_mask[batch_index, :length] = True
    return packed, packed_mask


def normalize_condition(condition: torch.Tensor) -> torch.Tensor:
    if condition.ndim not in {2, 3}:
        raise ValueError(
            f"condition must be [B,D] or [B,T,D], got {tuple(condition.shape)}"
        )
    return F.layer_norm(condition.float(), condition.shape[-1:])


def _validate_dense_mask(
    mask: torch.Tensor,
    tensor: torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    return normalize_sequence_mask(
        mask,
        sequence_shape=tensor.shape[:2],
        device=tensor.device,
        name=name,
        require_non_empty=True,
    )


def tokenwise_condition_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
    *,
    student_token_ids: torch.Tensor,
    teacher_token_ids: torch.Tensor,
    smooth_l1_weight: float = 0.1,
) -> torch.Tensor:
    """Align corresponding tokens after proving token IDs are identical."""
    if student.shape != teacher.shape:
        raise ValueError(
            f"Student and teacher shapes differ: {student.shape} vs {teacher.shape}"
        )
    if student.ndim != 3:
        raise ValueError("student and teacher must have shape [B,T,D]")
    if float(smooth_l1_weight) < 0:
        raise ValueError("smooth_l1_weight must be non-negative")
    mask = _validate_dense_mask(mask, student, name="mask")
    teacher = teacher.detach().to(
        device=student.device,
        non_blocking=True,
    )
    expected_token_shape = student.shape[:2]
    if student_token_ids.shape != expected_token_shape:
        raise ValueError("student_token_ids shape does not match conditions")
    if teacher_token_ids.shape != expected_token_shape:
        raise ValueError("teacher_token_ids shape does not match conditions")
    student_token_ids = student_token_ids.to(mask.device)
    teacher_token_ids = teacher_token_ids.to(mask.device)
    if not torch.equal(
        student_token_ids[mask],
        teacher_token_ids[mask],
    ):
        raise ValueError("Tokenwise alignment requires identical token IDs")

    student_normalized = normalize_condition(student)
    teacher_normalized = normalize_condition(teacher)
    cosine_loss = 1.0 - F.cosine_similarity(
        student_normalized,
        teacher_normalized,
        dim=-1,
    )
    smooth_l1 = F.smooth_l1_loss(
        student_normalized,
        teacher_normalized,
        reduction="none",
    ).mean(dim=-1)
    mask_float = mask.to(cosine_loss.dtype)
    loss = cosine_loss + float(smooth_l1_weight) * smooth_l1
    return (loss * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def masked_mean(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape [B,T,D]")
    mask = _validate_dense_mask(mask, hidden_states, name="mask")
    mask_float = mask.to(hidden_states.dtype).unsqueeze(-1)
    return (hidden_states * mask_float).sum(dim=1) / mask_float.sum(
        dim=1
    ).clamp_min(1.0)


def pooled_condition_loss(
    student: torch.Tensor,
    student_mask: torch.Tensor,
    teacher: torch.Tensor,
    teacher_mask: torch.Tensor,
) -> torch.Tensor:
    """Align masked means when student/teacher tokenizations differ."""
    if student.ndim != 3 or teacher.ndim != 3:
        raise ValueError("student and teacher must have shape [B,T,D]")
    if student.shape[0] != teacher.shape[0]:
        raise ValueError("student and teacher batch sizes differ")
    if student.shape[-1] != teacher.shape[-1]:
        raise ValueError("student and teacher hidden dimensions differ")
    teacher = teacher.detach().to(
        device=student.device,
        non_blocking=True,
    )
    student_pooled = normalize_condition(masked_mean(student, student_mask))
    teacher_pooled = normalize_condition(
        masked_mean(teacher, teacher_mask)
    )
    return (
        1.0
        - F.cosine_similarity(student_pooled, teacher_pooled, dim=-1)
    ).mean()


def masked_mean_norm(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Per-sample mean L2 norm over selected sequence positions."""
    norms = hidden_states.float().norm(dim=-1, p=2)
    mask = normalize_sequence_mask(
        mask,
        sequence_shape=norms.shape,
        device=norms.device,
        name="mask",
        require_non_empty=True,
    )
    mask_float = mask.to(norms.dtype)
    return (norms * mask_float).sum(dim=1) / mask_float.sum(dim=1)


def configure_adapter_only_training(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    adapter = getattr(model, "current_task_adapter", None)
    if adapter is None:
        raise RuntimeError("Current-task adapter is not initialized")
    for parameter in adapter.parameters():
        parameter.requires_grad = True


def report_trainable_parameters(model: nn.Module) -> dict[str, float | int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_ratio": trainable / max(total, 1),
    }
