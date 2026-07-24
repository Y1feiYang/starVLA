"""Residual adapter for CURRENT_TASK token conditions."""

from __future__ import annotations

import torch
from torch import nn


def normalize_sequence_mask(
    mask: torch.Tensor,
    *,
    sequence_shape: tuple[int, int],
    device: torch.device,
    name: str,
    require_non_empty: bool,
    valid_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Validate and move a binary ``[B,S]`` sequence mask."""
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if mask.ndim != 2:
        raise ValueError(
            f"{name} must have shape [B,S], got {tuple(mask.shape)}"
        )
    if tuple(mask.shape) != tuple(sequence_shape):
        raise ValueError(
            f"{name} shape {tuple(mask.shape)} does not match "
            f"sequence shape {tuple(sequence_shape)}"
        )
    if mask.dtype != torch.bool:
        if mask.is_floating_point() and not torch.isfinite(mask).all():
            raise ValueError(f"{name} contains non-finite values")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError(f"{name} must contain only boolean/0/1 values")
    mask = mask.to(device=device, dtype=torch.bool)
    if require_non_empty and torch.any(mask.sum(dim=1) == 0):
        raise ValueError(f"Each sample must select at least one token in {name}")

    if valid_attention_mask is not None:
        valid_attention_mask = normalize_sequence_mask(
            valid_attention_mask,
            sequence_shape=sequence_shape,
            device=device,
            name="valid_attention_mask",
            require_non_empty=True,
        )
        if torch.any(mask & ~valid_attention_mask):
            raise ValueError(f"{name} must not select padding/invalid tokens")
    return mask


class CurrentTaskConditionAdapter(nn.Module):
    """Correct only CURRENT_TASK token conditions before the action head."""

    def __init__(
        self,
        hidden_dim: int,
        bottleneck_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if bottleneck_dim <= 0:
            raise ValueError("bottleneck_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0,1)")

        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.down = nn.Linear(self.hidden_dim, self.bottleneck_dim, bias=True)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(float(dropout))
        self.up = nn.Linear(self.bottleneck_dim, self.hidden_dim, bias=True)

        # The residual branch starts at exactly zero. A second zero gate would
        # block useful gradients and is intentionally not used.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def compute_delta(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [B,S,D], "
                f"got {tuple(hidden_states.shape)}"
            )
        if hidden_states.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden dim {self.hidden_dim}, "
                f"got {hidden_states.shape[-1]}"
            )
        delta = self.norm(hidden_states)
        delta = self.down(delta)
        delta = self.activation(delta)
        delta = self.dropout(delta)
        return self.up(delta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        current_task_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if current_task_mask is None:
            return hidden_states
        mask = normalize_sequence_mask(
            current_task_mask,
            sequence_shape=hidden_states.shape[:2],
            device=hidden_states.device,
            name="current_task_mask",
            require_non_empty=True,
        )
        delta = self.compute_delta(hidden_states)
        return hidden_states + mask.to(hidden_states.dtype).unsqueeze(-1) * delta
