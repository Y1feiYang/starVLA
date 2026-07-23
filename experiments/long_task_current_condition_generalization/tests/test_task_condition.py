import torch

from starVLA.model.framework.VLM4A.task_condition import (
    align_rendered_tokens_to_multimodal,
    select_task_body,
)


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self):
        self.ids = [10, 99, 11, 12, 13]
        self.offsets = [(0, 1), (1, 2), (2, 8), (8, 13), (13, 14)]

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        assert text == "xIput bowl!"
        return {"input_ids": self.ids, "offset_mapping": self.offsets}

    def decode(self, ids, skip_special_tokens=False):
        table = {11: "put", 12: " bowl"}
        return "".join(table[item] for item in ids)


def test_alignment_expands_only_image_placeholder():
    mapping = align_rendered_tokens_to_multimodal(
        [10, 99, 11], [10, 99, 99, 99, 11], image_token_id=99
    )
    assert mapping == [(0,), (1, 2, 3), (4,)]


def test_task_selection_uses_offsets_mapped_to_final_sequence():
    tokenizer = FakeTokenizer()
    final_ids = torch.tensor([0, 10, 99, 99, 99, 11, 12, 13])
    attention = torch.tensor([0, 1, 1, 1, 1, 1, 1, 1])
    hidden = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3)
    selection = select_task_body(
        tokenizer=tokenizer,
        rendered_text="xIput bowl!",
        instruction="put bowl",
        instruction_char_span=(3, 12),
        final_input_ids=final_ids,
        final_attention_mask=attention,
        hidden_states=hidden,
        image_token_id=99,
    )
    assert selection.token_ids.tolist() == [11, 12]
    assert selection.positions.tolist() == [5, 6]
    assert torch.equal(selection.hidden_states, hidden[[5, 6]])
