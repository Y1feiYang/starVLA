#!/usr/bin/env python3
"""Inspect the real checkpoint path before any cache is produced."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from starVLA.model.framework.base_framework import baseframework

from experiments.long_task_current_condition_generalization.teacher_condition_cache.dataset import (
    LiberoGoalFrameLoader,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    read_jsonl_index,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/long_task_current_condition_generalization/configs/cache.yaml",
    )
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    record = read_jsonl_index(args.index)[0]
    loader = LiberoGoalFrameLoader(
        config["dataset_root"], image_size=tuple(config["image_size"])
    )
    first = loader.load(record)
    second = loader.load(record)
    image_repeat_equal = all(
        image_a.tobytes() == image_b.tobytes()
        for image_a, image_b in zip(first["image"], second["image"])
    )

    checkpoint = (repo_root / config["checkpoint_path"]).resolve()
    teacher = baseframework.from_pretrained(str(checkpoint))
    teacher.requires_grad_(False).eval()
    teacher = teacher.to(device=args.device, dtype=torch.bfloat16)
    with torch.inference_mode():
        encoded = teacher.encode_action_condition(
            images=[first["image"]],
            instructions=[first["lang"]],
            condition_source="task_body",
        )
        qwen_inputs_again, _ = (
            teacher.qwen_vl_interface.build_qwenvl_inputs_with_prompt_metadata(
                images=[second["image"]],
                instructions=[second["lang"]],
            )
        )

    qwen_inputs = encoded["qwen_inputs"]
    pixel_repeat_equal = torch.equal(
        qwen_inputs["pixel_values"].detach().cpu(),
        qwen_inputs_again["pixel_values"].detach().cpu(),
    )
    selection = encoded["selections"][0]
    action_model = teacher.action_model
    cross_dim = int(action_model.model.config.cross_attention_dim)
    report = {
        "checkpoint": str(checkpoint),
        "model_class": f"{type(teacher).__module__}.{type(teacher).__name__}",
        "framework_forward": "Qwen_GR00T.forward / Qwen_GR00T.predict_action",
        "shared_condition_interface": "Qwen_GR00T.encode_action_condition",
        "vlm_class": f"{type(teacher.qwen_vl_interface.model).__module__}.{type(teacher.qwen_vl_interface.model).__name__}",
        "vlm_hidden_layer": -1,
        "vlm_hidden_shape": list(encoded["original_hidden_states"].shape),
        "action_encoder_hidden_states_shape": list(
            encoded["original_hidden_states"].shape
        ),
        "action_encoder_attention_mask_shape": list(
            encoded["original_attention_mask"].shape
        ),
        "action_cross_attention_dim": cross_dim,
        "projector_between_vlm_and_action_head": False,
        "projector_evidence": (
            "Qwen_GR00T passes last_hidden directly as vl_embs; "
            "FlowmatchingActionHead passes vl_embs directly as "
            "DiT encoder_hidden_states."
        ),
        "task_body_condition_shape": list(selection.hidden_states.shape),
        "task_body_token_ids": selection.token_ids.detach().cpu().tolist(),
        "task_body_decoded": selection.decoded_text,
        "short_task": first["lang"],
        "rendered_prompt": encoded["prompt_metadata"][0]["rendered_text"],
        "cot_prompt": teacher.config.datasets.vla_data.get("CoT_prompt", None),
        "input_ids_shape": list(qwen_inputs["input_ids"].shape),
        "pixel_values_shape": list(qwen_inputs["pixel_values"].shape),
        "image_grid_thw": qwen_inputs["image_grid_thw"].detach().cpu().tolist(),
        "image_token_count": int(
            qwen_inputs["input_ids"].eq(teacher.image_token_id).sum().item()
        ),
        "image_loader_repeat_equal": image_repeat_equal,
        "processor_pixel_repeat_equal": pixel_repeat_equal,
        "random_image_augmentation": False,
        "sample_unit": (
            "one (task, episode, frame) with two camera images; frames lacking "
            "a complete 8-step future action chunk are excluded"
        ),
        "teacher_eval": not teacher.training,
        "teacher_trainable_parameter_count": sum(
            parameter.numel()
            for parameter in teacher.parameters()
            if parameter.requires_grad
        ),
        "finite_task_condition": bool(
            torch.isfinite(selection.hidden_states.float()).all().item()
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
