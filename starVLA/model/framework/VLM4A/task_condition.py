"""Utilities for locating task-body tokens in Qwen multimodal sequences.

The rendered chat template contains one ``<|image_pad|>`` token per image,
while the multimodal processor expands each placeholder into many positions.
We therefore align the complete rendered token stream to the final processor
stream and map character offsets through that alignment.  This avoids
guessing token ranges or searching for the task as an arbitrary subsequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class TaskBodySelection:
    token_ids: torch.Tensor
    positions: torch.Tensor
    hidden_states: torch.Tensor
    decoded_text: str


def align_rendered_tokens_to_multimodal(
    rendered_ids: Sequence[int],
    final_ids: Sequence[int],
    *,
    image_token_id: int,
) -> list[tuple[int, ...]]:
    """Map every rendered token to one or more positions in processor output."""
    mapping: list[tuple[int, ...]] = []
    final_index = 0
    for rendered_index, token_id in enumerate(rendered_ids):
        if final_index >= len(final_ids):
            raise ValueError(
                f"multimodal sequence ended before rendered token {rendered_index}"
            )
        if token_id == image_token_id:
            start = final_index
            while (
                final_index < len(final_ids)
                and final_ids[final_index] == image_token_id
            ):
                final_index += 1
            if final_index == start:
                raise ValueError(
                    f"image placeholder {rendered_index} was not expanded"
                )
            mapping.append(tuple(range(start, final_index)))
            continue
        if final_ids[final_index] != token_id:
            raise ValueError(
                "rendered/final token mismatch at "
                f"rendered={rendered_index}, final={final_index}: "
                f"{token_id} != {final_ids[final_index]}"
            )
        mapping.append((final_index,))
        final_index += 1
    if final_index != len(final_ids):
        raise ValueError(
            f"unconsumed multimodal tokens: consumed={final_index}, total={len(final_ids)}"
        )
    return mapping


def select_task_body(
    *,
    tokenizer: Any,
    rendered_text: str,
    instruction: str,
    instruction_char_span: tuple[int, int],
    final_input_ids: torch.Tensor,
    final_attention_mask: torch.Tensor,
    hidden_states: torch.Tensor,
    image_token_id: int,
) -> TaskBodySelection:
    """Select the hidden states whose rendered-token offsets overlap the task."""
    valid_positions = torch.nonzero(
        final_attention_mask.to(dtype=torch.bool), as_tuple=False
    ).flatten()
    valid_ids = final_input_ids[valid_positions].tolist()
    rendered = tokenizer(
        rendered_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    rendered_ids = rendered["input_ids"]
    offsets = rendered["offset_mapping"]
    mapping = align_rendered_tokens_to_multimodal(
        rendered_ids,
        valid_ids,
        image_token_id=image_token_id,
    )

    char_start, char_end = instruction_char_span
    rendered_task_indices = [
        index
        for index, (start, end) in enumerate(offsets)
        if end > char_start and start < char_end
    ]
    if not rendered_task_indices:
        raise ValueError(f"no tokens overlap instruction span {instruction_char_span}")

    relative_positions = [
        position
        for index in rendered_task_indices
        for position in mapping[index]
    ]
    absolute_positions = valid_positions[
        torch.tensor(relative_positions, device=valid_positions.device)
    ]
    task_ids = final_input_ids[absolute_positions]
    decoded = tokenizer.decode(
        task_ids.detach().cpu().tolist(),
        skip_special_tokens=False,
    )
    if decoded.strip() != instruction.strip():
        raise ValueError(
            "task token decode mismatch: "
            f"decoded={decoded!r}, instruction={instruction!r}"
        )
    return TaskBodySelection(
        token_ids=task_ids,
        positions=absolute_positions,
        hidden_states=hidden_states[absolute_positions],
        decoded_text=decoded,
    )


def select_task_body_batch(
    *,
    tokenizer: Any,
    prompt_metadata: list[dict[str, Any]],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    hidden_states: torch.Tensor,
    image_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[TaskBodySelection]]:
    """Select and pad task-body conditions for a batch."""
    selections = [
        select_task_body(
            tokenizer=tokenizer,
            rendered_text=metadata["rendered_text"],
            instruction=metadata["instruction"],
            instruction_char_span=tuple(metadata["instruction_char_span"]),
            final_input_ids=input_ids[index],
            final_attention_mask=attention_mask[index],
            hidden_states=hidden_states[index],
            image_token_id=image_token_id,
        )
        for index, metadata in enumerate(prompt_metadata)
    ]
    padded_hidden = pad_sequence(
        [selection.hidden_states for selection in selections],
        batch_first=True,
    )
    padded_ids = pad_sequence(
        [selection.token_ids for selection in selections],
        batch_first=True,
        padding_value=int(getattr(tokenizer, "pad_token_id", 0) or 0),
    )
    lengths = torch.tensor(
        [selection.token_ids.numel() for selection in selections],
        device=input_ids.device,
    )
    positions = torch.arange(
        padded_ids.shape[1], device=input_ids.device
    ).unsqueeze(0)
    padded_mask = positions < lengths.unsqueeze(1)
    return padded_hidden, padded_mask, padded_ids, selections
