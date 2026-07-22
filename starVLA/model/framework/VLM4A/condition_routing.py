"""Parameter-free routing of VLM tokens exposed to an action head."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class MarkerSpan:
    start: int
    end: int


def _token_ids(tokenizer, text: str) -> tuple[int, ...]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return tuple(int(value) for value in ids)


def build_marker_patterns(tokenizer, marker: str) -> tuple[tuple[int, ...], ...]:
    """Tokenize a marker in contexts that commonly change BPE boundaries."""
    if not marker:
        raise ValueError("Marker must be non-empty")
    # Qwen BPE boundaries depend on adjacent whitespace and punctuation.  In
    # released StarVLA checkpoints the training CoT template appends a period
    # directly after ``{instruction}``, hence the explicit punctuation cases.
    prefixes = ("", "\n", "\n\n", " ")
    suffixes = ("", "\n", "\n\n", ".", ". ", ".\n")
    variants = tuple(f"{prefix}{marker}{suffix}" for prefix in prefixes for suffix in suffixes)
    patterns = []
    for variant in variants:
        pattern = _token_ids(tokenizer, variant)
        if pattern and pattern not in patterns:
            patterns.append(pattern)
    if not patterns:
        raise ValueError(f"Tokenizer produced no ids for marker {marker!r}")
    return tuple(patterns)


def _overlap(left: MarkerSpan, right: MarkerSpan) -> bool:
    return left.start < right.end and right.start < left.end


def find_unique_marker(
    token_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    patterns: tuple[tuple[int, ...], ...],
    *,
    marker_name: str,
    search_after: int = 0,
) -> MarkerSpan:
    """Find one logical marker, merging overlapping contextual matches."""
    ids = [int(value) for value in token_ids.tolist()]
    valid = [bool(value) for value in valid_mask.tolist()]
    matches: set[MarkerSpan] = set()
    for pattern in patterns:
        width = len(pattern)
        for start in range(max(0, search_after), len(ids) - width + 1):
            end = start + width
            if all(valid[start:end]) and tuple(ids[start:end]) == pattern:
                matches.add(MarkerSpan(start, end))

    groups: list[list[MarkerSpan]] = []
    for match in sorted(matches, key=lambda span: (span.start, span.end)):
        overlapping = [group for group in groups if any(_overlap(match, item) for item in group)]
        if not overlapping:
            groups.append([match])
            continue
        merged = [match]
        for group in overlapping:
            merged.extend(group)
            groups.remove(group)
        groups.append(merged)

    if len(groups) != 1:
        raise ValueError(
            f"Expected exactly one {marker_name} marker after index {search_after}, "
            f"found {len(groups)} logical matches"
        )
    # Prefer the most contextual match. For start markers this consumes a
    # following newline; for end markers it consumes a preceding newline.
    return max(groups[0], key=lambda span: (span.end - span.start, -span.start))


def resolve_image_token_id(model_config, tokenizer, *, fallback: int | None = None) -> int:
    """Resolve Qwen's existing image-pad token without changing the vocabulary."""
    candidates = [
        getattr(model_config, "image_token_id", None),
        getattr(getattr(model_config, "text_config", None), "image_token_id", None),
    ]
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if convert is not None:
        candidates.append(convert("<|image_pad|>"))
    candidates.append(fallback)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for value in candidates:
        if value is None:
            continue
        value = int(value)
        if value >= 0 and value != unk_id:
            return value
    raise ValueError("Could not resolve an existing image token id")


def route_action_condition(
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer,
    image_token_id: int,
    current_start: str = "<CURRENT_TASK>",
    current_end: str = "</CURRENT_TASK>",
    strict: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep image-token and CURRENT_TASK-content hidden states only."""
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be [B,L], got {tuple(input_ids.shape)}")
    if hidden_states.ndim != 3:
        raise ValueError(
            f"hidden_states must be [B,L,D], got {tuple(hidden_states.shape)}"
        )
    if input_ids.shape != attention_mask.shape:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} does not match "
            f"input_ids {tuple(input_ids.shape)}"
        )
    if input_ids.shape != hidden_states.shape[:2]:
        raise ValueError(
            f"input_ids sequence shape {tuple(input_ids.shape)} does not match hidden_states "
            f"{tuple(hidden_states.shape[:2])}; multimodal position mapping is required"
        )

    start_patterns = build_marker_patterns(tokenizer, current_start)
    end_patterns = build_marker_patterns(tokenizer, current_end)
    selected = []
    for batch_index in range(input_ids.shape[0]):
        valid_mask = attention_mask[batch_index].bool()
        try:
            start = find_unique_marker(
                input_ids[batch_index],
                valid_mask,
                start_patterns,
                marker_name=f"start {current_start}",
            )
            end = find_unique_marker(
                input_ids[batch_index],
                valid_mask,
                end_patterns,
                marker_name=f"end {current_end}",
                search_after=start.end,
            )
            if end.start < start.end:
                raise ValueError("CURRENT_TASK end marker is not after its start marker")
            if end.start == start.end:
                raise ValueError("CURRENT_TASK content is empty")
            current_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
            current_mask[start.end : end.start] = True
            current_mask &= valid_mask
            if not current_mask.any():
                raise ValueError("CURRENT_TASK content is empty")
            vision_mask = input_ids[batch_index].eq(int(image_token_id)) & valid_mask
            if not vision_mask.any():
                raise ValueError(f"No image token id {image_token_id} found")
            keep_mask = vision_mask | current_mask
            selected.append(hidden_states[batch_index][keep_mask])
        except ValueError:
            if strict:
                raise
            warnings.warn(
                f"Condition routing failed for sample {batch_index}; using the full valid sequence",
                RuntimeWarning,
                stacklevel=2,
            )
            selected.append(hidden_states[batch_index][valid_mask])

    routed_hidden = pad_sequence(selected, batch_first=True, padding_value=0.0)
    lengths = torch.tensor(
        [sequence.shape[0] for sequence in selected], device=routed_hidden.device
    )
    positions = torch.arange(routed_hidden.shape[1], device=routed_hidden.device)[None]
    routed_mask = positions < lengths[:, None]
    return routed_hidden, routed_mask


def select_action_condition(
    *,
    mode: str,
    input_ids: torch.Tensor | None,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    tokenizer,
    image_token_id: int,
    current_start: str = "<CURRENT_TASK>",
    current_end: str = "</CURRENT_TASK>",
    strict: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply configured routing while making ``full`` an exact identity path."""
    if mode == "full":
        return hidden_states, attention_mask
    if mode != "vision_current":
        raise ValueError(f"Unsupported condition routing mode: {mode!r}")
    if input_ids is None or attention_mask is None:
        raise ValueError("vision_current routing requires input_ids and attention_mask")
    return route_action_condition(
        input_ids=input_ids,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        tokenizer=tokenizer,
        image_token_id=image_token_id,
        current_start=current_start,
        current_end=current_end,
        strict=strict,
    )
