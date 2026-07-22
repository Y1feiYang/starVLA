from __future__ import annotations

from types import SimpleNamespace
import copy

import pytest
import torch
from torch.distributions import Beta

from starVLA.model.framework.VLM4A.condition_routing import (
    build_action_condition,
    build_action_condition_masks,
    condition_token_counts,
)
from starVLA.model.modules.action_model.GR00T_ActionHeader import (
    FlowmatchingActionHead,
)


IMAGE_ID = 999


class CharacterTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False):
        assert not add_special_tokens
        return {"input_ids": [ord(character) for character in text]}


def prompt(current: str = "Turn on the stove.") -> str:
    return (
        "<LONG_TASK>\n"
        "Task 1: Put the bowl on the plate.\n"
        "Task 2: Turn on the stove.\n"
        "</LONG_TASK>\n\n"
        "<CURRENT_TASK>\n"
        f"{current}\n"
        "</CURRENT_TASK>"
    )


def batch_inputs(currents=("Turn on the stove.", "Put the bowl on the plate.")):
    tokenizer = CharacterTokenizer()
    sequences = [
        [101, IMAGE_ID, IMAGE_ID, *tokenizer(prompt(current))["input_ids"], 102]
        for current in currents
    ]
    width = max(map(len, sequences)) + 3
    input_ids = torch.zeros((len(sequences), width), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        input_ids[index, : len(sequence)] = torch.tensor(sequence)
        attention_mask[index, : len(sequence)] = 1
    return tokenizer, input_ids, attention_mask


@pytest.mark.parametrize("include_end", [False, True])
def test_masked_shape_identity_and_original_positions(include_end):
    tokenizer, input_ids, attention_mask = batch_inputs()
    full_hidden = torch.randn(*input_ids.shape, 5)
    routed_hidden, routed_mask = build_action_condition(
        input_ids,
        full_hidden,
        attention_mask,
        tokenizer,
        IMAGE_ID,
        mode="vision_current_masked",
        include_current_end_marker=include_end,
    )
    assert routed_hidden is full_hidden
    assert routed_hidden.shape == full_hidden.shape
    assert routed_mask.shape == attention_mask.shape
    assert torch.equal(routed_hidden, full_hidden)


def test_long_task_hidden_and_chat_tail_are_invisible():
    tokenizer, input_ids, attention_mask = batch_inputs(("Turn on the stove.",))
    masks = build_action_condition_masks(
        input_ids, attention_mask, tokenizer, IMAGE_ID, include_current_end_marker=True
    )
    decoded_visible = "".join(
        chr(token)
        for token in input_ids[0, masks.keep[0]].tolist()
        if token != IMAGE_ID
    )
    assert "Task 1" not in decoded_visible
    assert "Task 2" not in decoded_visible
    assert "<CURRENT_TASK>" not in decoded_visible
    assert decoded_visible == "Turn on the stove.\n</CURRENT_TASK>"
    assert not masks.keep[0, 0]
    tail_index = int(attention_mask[0].sum().item()) - 1
    assert not masks.keep[0, tail_index]


def test_current_body_end_vision_and_padding_masks():
    tokenizer, input_ids, attention_mask = batch_inputs(("Turn on the stove.",))
    without_end = build_action_condition_masks(
        input_ids, attention_mask, tokenizer, IMAGE_ID, include_current_end_marker=False
    )
    with_end = build_action_condition_masks(
        input_ids, attention_mask, tokenizer, IMAGE_ID, include_current_end_marker=True
    )
    assert int(with_end.vision.sum()) == 2
    assert int(with_end.current_body.sum()) == len("Turn on the stove.")
    assert int(with_end.current_end.sum()) == len("\n</CURRENT_TASK>")
    assert not torch.any(without_end.keep & without_end.current_end)
    assert torch.all(with_end.keep[with_end.current_end])
    assert not torch.any(with_end.keep & ~attention_mask.bool())


def test_compact_c1_c2_and_token_diagnostics():
    tokenizer, input_ids, attention_mask = batch_inputs(("Turn on the stove.",))
    hidden = input_ids.float().unsqueeze(-1)
    c1_hidden, c1_mask = build_action_condition(
        input_ids,
        hidden,
        attention_mask,
        tokenizer,
        IMAGE_ID,
        mode="vision_current_compact",
        include_current_end_marker=False,
    )
    c2_hidden, c2_mask = build_action_condition(
        input_ids,
        hidden,
        attention_mask,
        tokenizer,
        IMAGE_ID,
        mode="vision_current_compact",
        include_current_end_marker=True,
    )
    assert int(c2_mask.sum()) > int(c1_mask.sum())
    assert c2_hidden.shape[1] > c1_hidden.shape[1]
    counts = condition_token_counts(
        input_ids,
        attention_mask,
        tokenizer,
        IMAGE_ID,
        include_current_end_marker=True,
    )[0]
    assert counts["visible_tokens"] == int(c2_mask.sum())
    assert counts["vision_tokens"] == 2
    assert counts["current_end_tokens"] > 0


def test_full_mode_is_exact_identity():
    tokenizer, input_ids, attention_mask = batch_inputs(("Turn on the stove.",))
    hidden = torch.randn(*input_ids.shape, 3)
    routed_hidden, routed_mask = build_action_condition(
        input_ids,
        hidden,
        attention_mask,
        tokenizer,
        IMAGE_ID,
        mode="full",
    )
    assert routed_hidden is hidden
    assert routed_mask is attention_mask


def test_masked_route_preserves_gradient_and_frozen_vlm_has_no_grad():
    tokenizer, input_ids, attention_mask = batch_inputs(("Turn on the stove.",))
    frozen_vlm = torch.nn.Linear(4, 6)
    frozen_vlm.requires_grad_(False)
    vlm_input = torch.randn(1, input_ids.shape[1], 4, requires_grad=True)
    full_hidden = frozen_vlm(vlm_input)
    full_hidden.retain_grad()
    routed_hidden, routed_mask = build_action_condition(
        input_ids,
        full_hidden,
        attention_mask,
        tokenizer,
        IMAGE_ID,
        mode="vision_current_masked",
    )
    action_head = torch.nn.Linear(6, 2)
    action_head(routed_hidden[routed_mask]).square().mean().backward()
    assert full_hidden.grad is not None
    assert full_hidden.grad.abs().sum() > 0
    assert vlm_input.grad is not None
    assert all(parameter.grad is None for parameter in frozen_vlm.parameters())
    assert action_head.weight.grad is not None
    assert action_head.weight.grad.abs().sum() > 0


def test_frozen_teacher_accumulates_no_gradient():
    teacher = torch.nn.Linear(4, 2).requires_grad_(False)
    student = torch.nn.Linear(4, 2)
    value = torch.randn(3, 4)
    with torch.no_grad():
        teacher_output = teacher(value)
    loss = (student(value) - teacher_output).square().mean()
    loss.backward()
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert student.weight.grad is not None


def test_teacher_student_can_share_exact_flow_random_condition():
    head = FlowmatchingActionHead.__new__(FlowmatchingActionHead)
    torch.nn.Module.__init__(head)
    head.beta_dist = Beta(1.5, 1.0)
    head.config = SimpleNamespace(noise_s=0.999)
    head.num_timestep_buckets = 1000
    actions = torch.randn(2, 8, 7)
    shared = head.sample_flow_matching_inputs(actions)
    head._validate_flow_matching_inputs(actions, shared)
    teacher_inputs = shared
    student_inputs = shared
    assert teacher_inputs.noise.data_ptr() == student_inputs.noise.data_ptr()
    assert teacher_inputs.time.data_ptr() == student_inputs.time.data_ptr()
    assert (
        teacher_inputs.noisy_trajectory.data_ptr()
        == student_inputs.noisy_trajectory.data_ptr()
    )


def test_action_head_forward_reuses_shared_flow_inputs_without_resampling():
    class TinyActionEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(2, 4)

        def forward(self, actions, timesteps):
            assert timesteps.shape == (actions.shape[0],)
            return self.projection(actions)

    class IdentityDiT(torch.nn.Module):
        def forward(self, *, hidden_states, **kwargs):
            return hidden_states

    head = FlowmatchingActionHead.__new__(FlowmatchingActionHead)
    torch.nn.Module.__init__(head)
    head.beta_dist = Beta(1.5, 1.0)
    head.config = SimpleNamespace(noise_s=0.999, add_pos_embed=False)
    head.num_timestep_buckets = 1000
    head.action_encoder = TinyActionEncoder()
    head.state_encoder = None
    head.future_tokens = torch.nn.Embedding(1, 4)
    head.model = IdentityDiT()
    head.action_decoder = torch.nn.Linear(4, 2)

    actions = torch.randn(2, 3, 2)
    condition = torch.randn(2, 5, 4)
    mask = torch.ones(2, 5, dtype=torch.bool)
    shared = head.sample_flow_matching_inputs(actions)
    teacher = copy.deepcopy(head).requires_grad_(False)
    with torch.no_grad():
        teacher_output = teacher(
            condition,
            actions,
            encoder_attention_mask=mask,
            flow_matching_inputs=shared,
            return_outputs=True,
        )
    student_output = head(
        condition,
        actions,
        encoder_attention_mask=mask,
        flow_matching_inputs=shared,
        return_outputs=True,
    )
    assert torch.equal(
        teacher_output["flow_matching_inputs"].noise,
        student_output["flow_matching_inputs"].noise,
    )
    assert torch.equal(
        teacher_output["pred_velocity"], student_output["pred_velocity"]
    )
    student_output["loss"].backward()
    assert any(parameter.grad is not None for parameter in head.parameters())
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_masked_route_rejects_missing_markers_in_strict_mode():
    tokenizer, input_ids, attention_mask = batch_inputs(("Turn on the stove.",))
    broken = input_ids.clone()
    broken[broken == ord("<")] = ord("[")
    with pytest.raises(ValueError, match="marker"):
        build_action_condition(
            broken,
            torch.randn(*broken.shape, 3),
            attention_mask,
            tokenizer,
            IMAGE_ID,
            mode="vision_current_masked",
        )
