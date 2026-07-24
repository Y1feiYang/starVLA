"""Exact state-dict compatibility for newly introduced optional modules."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


_ALLOWED_MISSING_PREFIXES = ("current_task_adapter.",)


def load_state_dict_with_adapter_compat(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
):
    """Load strictly except for Adapter parameters absent from old checkpoints."""
    incompatible = model.load_state_dict(state_dict, strict=False)
    invalid_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(_ALLOWED_MISSING_PREFIXES)
    ]
    if invalid_missing:
        raise RuntimeError(f"Unexpected missing keys: {invalid_missing}")
    adapter_keys = {
        key
        for key in model.state_dict()
        if key.startswith(_ALLOWED_MISSING_PREFIXES)
    }
    missing_adapter_keys = set(incompatible.missing_keys)
    if missing_adapter_keys and missing_adapter_keys != adapter_keys:
        raise RuntimeError(
            "Checkpoint contains only a partial current-task Adapter; "
            f"missing keys: {sorted(missing_adapter_keys)}"
        )
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected checkpoint keys: {list(incompatible.unexpected_keys)}"
        )
    return incompatible
