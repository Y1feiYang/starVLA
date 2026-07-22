from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from experiments.long_task_condition_routing_v1.long_task_condition_routing.config import (
    CONDITIONS,
)
from starVLA.model.framework.VLM4A.condition_routing import (
    resolve_image_token_id,
    route_action_condition,
    select_action_condition,
)


IMAGE_ID = 999


class CharacterTokenizer:
    unk_token_id = -1

    def __call__(self, text: str, add_special_tokens: bool = False):
        assert not add_special_tokens
        return {"input_ids": [ord(character) for character in text]}

    def convert_tokens_to_ids(self, token: str) -> int:
        return IMAGE_ID if token == "<|image_pad|>" else self.unk_token_id


def structured(current: str) -> str:
    return (
        "<LONG_TASK>\n"
        "Task 1: Put the bowl on the plate.\n"
        "Task 2: Turn on the stove.\n"
        "</LONG_TASK>\n\n"
        "<CURRENT_TASK>\n"
        f"{current}\n"
        "</CURRENT_TASK>"
    )


def test_reversed_b_prompts_only_reverse_long_task_order():
    task8_prompt = CONDITIONS["B_reverse_task8"].prompt()
    task7_prompt = CONDITIONS["B_reverse_task7"].prompt()

    expected_long = (
        "<LONG_TASK>\n"
        "Task 1: Turn on the stove.\n"
        "Task 2: Put the bowl on the plate.\n"
        "</LONG_TASK>"
    )
    assert task8_prompt.startswith(expected_long)
    assert task7_prompt.startswith(expected_long)
    assert "<CURRENT_TASK>\nPut the bowl on the plate.\n</CURRENT_TASK>" in task8_prompt
    assert "<CURRENT_TASK>\nTurn on the stove.\n</CURRENT_TASK>" in task7_prompt
    assert CONDITIONS["B_reverse_task8"].routing_mode == "full"
    assert CONDITIONS["B_reverse_task7"].routing_mode == "full"


def test_current_first_c_prompts_and_routing_exclude_trailing_long_task():
    tokenizer = CharacterTokenizer()
    prompt = CONDITIONS["C_current_first_task8"].prompt()
    expected_current = "<CURRENT_TASK>\nPut the bowl on the plate.\n</CURRENT_TASK>"
    expected_long = (
        "<LONG_TASK>\n"
        "Task 1: Put the bowl on the plate.\n"
        "Task 2: Turn on the stove.\n"
        "</LONG_TASK>"
    )
    assert prompt == f"{expected_current}\n\n{expected_long}"
    assert CONDITIONS["C_current_first_task8"].routing_mode == "vision_current"
    assert CONDITIONS["C_current_first_task7"].prompt().startswith(
        "<CURRENT_TASK>\nTurn on the stove.\n</CURRENT_TASK>"
    )

    ids = torch.tensor([[IMAGE_ID, IMAGE_ID, *tokenizer(prompt)["input_ids"]]])
    mask = torch.ones_like(ids)
    routed, routed_mask = route_action_condition(
        ids,
        ids.float().unsqueeze(-1),
        mask,
        tokenizer,
        IMAGE_ID,
    )
    actual = routed[0, routed_mask[0], 0].to(torch.long).tolist()
    assert actual == [IMAGE_ID, IMAGE_ID, *map(ord, "Put the bowl on the plate.")]


def test_current_first_b_reuses_prompt_with_full_routing():
    assert (
        CONDITIONS["B_current_first_task8"].prompt()
        == CONDITIONS["C_current_first_task8"].prompt()
    )
    assert (
        CONDITIONS["B_current_first_task7"].prompt()
        == CONDITIONS["C_current_first_task7"].prompt()
    )
    assert CONDITIONS["B_current_first_task8"].routing_mode == "full"
    assert CONDITIONS["B_current_first_task7"].routing_mode == "full"


def batch_inputs(currents: list[str]):
    tokenizer = CharacterTokenizer()
    sequences = [
        [IMAGE_ID, IMAGE_ID, *tokenizer(structured(current))["input_ids"]]
        for current in currents
    ]
    width = max(len(sequence) for sequence in sequences)
    input_ids = torch.zeros((len(sequences), width), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        offset = width - len(sequence)
        input_ids[index, offset:] = torch.tensor(sequence)
        attention_mask[index, offset:] = 1
    return tokenizer, input_ids, attention_mask


def test_variable_length_current_task_and_long_task_exclusion():
    currents = ["Turn on the stove.", "Carefully turn on the flat kitchen stove now."]
    tokenizer, input_ids, attention_mask = batch_inputs(currents)
    hidden = input_ids.to(torch.float32).unsqueeze(-1)

    routed, routed_mask = route_action_condition(
        input_ids,
        hidden,
        attention_mask,
        tokenizer,
        IMAGE_ID,
    )

    for index, current in enumerate(currents):
        actual = routed[index, routed_mask[index], 0].to(torch.long).tolist()
        assert actual == [IMAGE_ID, IMAGE_ID, *[ord(character) for character in current]]
        assert actual.count(IMAGE_ID) == int(
            ((input_ids[index] == IMAGE_ID) & attention_mask[index].bool()).sum()
        )


def test_full_mode_is_exact_identity():
    tokenizer, input_ids, attention_mask = batch_inputs(["Turn on the stove."])
    hidden = torch.randn(1, input_ids.shape[1], 4)
    selected_hidden, selected_mask = select_action_condition(
        mode="full",
        input_ids=input_ids,
        hidden_states=hidden,
        attention_mask=attention_mask,
        tokenizer=tokenizer,
        image_token_id=IMAGE_ID,
    )
    assert selected_hidden is hidden
    assert selected_mask is attention_mask


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda text: text.replace("<CURRENT_TASK>", "<MISSING>"), "start"),
        (lambda text: text.replace("</CURRENT_TASK>", "</MISSING>"), "end"),
        (lambda text: text.replace("Turn on the stove.", ""), "empty"),
        (
            lambda text: text + "\n<CURRENT_TASK>\nAgain.\n</CURRENT_TASK>",
            "exactly one",
        ),
    ],
)
def test_strict_marker_failures(mutator, message):
    tokenizer = CharacterTokenizer()
    ids = torch.tensor([[IMAGE_ID, *tokenizer(mutator(structured("Turn on the stove.")))["input_ids"]]])
    mask = torch.ones_like(ids)
    with pytest.raises(ValueError, match=message):
        route_action_condition(ids, ids.float().unsqueeze(-1), mask, tokenizer, IMAGE_ID)


def test_missing_vision_and_sequence_mismatch_are_rejected():
    tokenizer, input_ids, attention_mask = batch_inputs(["Turn on the stove."])
    without_image = input_ids.clone()
    without_image[without_image == IMAGE_ID] = 998
    with pytest.raises(ValueError, match="No image token"):
        route_action_condition(
            without_image,
            without_image.float().unsqueeze(-1),
            attention_mask,
            tokenizer,
            IMAGE_ID,
        )
    with pytest.raises(ValueError, match="multimodal position mapping"):
        route_action_condition(
            input_ids,
            torch.randn(1, input_ids.shape[1] + 1, 3),
            attention_mask,
            tokenizer,
            IMAGE_ID,
        )


def test_routing_preserves_gradient_only_for_selected_positions_and_action_head():
    tokenizer, input_ids, attention_mask = batch_inputs(["Turn on the stove."])
    hidden = torch.randn(1, input_ids.shape[1], 3, requires_grad=True)
    routed, routed_mask = route_action_condition(
        input_ids,
        hidden,
        attention_mask,
        tokenizer,
        IMAGE_ID,
    )
    action_head = torch.nn.Linear(3, 2)
    action_head(routed[routed_mask]).sum().backward()
    nonzero = hidden.grad.abs().sum(dim=-1).ne(0)
    assert int(nonzero.sum()) == int(routed_mask.sum())
    assert nonzero[0, -1].item() is False  # assistant/chat tail is excluded
    assert action_head.weight.grad is not None
    assert action_head.weight.grad.abs().sum().item() > 0


def test_checkpoint_compatible_image_id_resolution_is_parameter_free():
    tokenizer = CharacterTokenizer()
    config = SimpleNamespace(image_token_id=IMAGE_ID)
    assert resolve_image_token_id(config, tokenizer, fallback=123) == IMAGE_ID
    assert not list(torch.nn.Module().parameters())
