#!/usr/bin/env python3
"""Validate old-checkpoint compatibility and zero-init regression on one frame."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.long_task_current_condition_generalization.teacher_condition_cache.dataset import (
    LiberoGoalFrameLoader,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    read_jsonl_index,
)
from starVLA.model.framework.base_framework import baseframework


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def max_abs(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-config",
        default=(
            "experiments/long_task_current_condition_generalization/"
            "configs/cache.yaml"
        ),
    )
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260724)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load(
        Path(args.cache_config).read_text(encoding="utf-8")
    )
    checkpoint = (repo_root / config["checkpoint_path"]).resolve()
    checkpoint_state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    checkpoint_has_adapter = any(
        key.startswith("current_task_adapter.") for key in checkpoint_state
    )
    del checkpoint_state

    record = read_jsonl_index(args.index)[0]
    sample = LiberoGoalFrameLoader(
        config["dataset_root"],
        image_size=tuple(config["image_size"]),
    ).load(record)
    model = baseframework.from_pretrained(str(checkpoint))
    model.requires_grad_(False).eval()
    model = model.to(device=args.device, dtype=torch.bfloat16)

    with torch.inference_mode():
        task_body = model.encode_action_condition(
            images=[sample["image"]],
            instructions=[sample["lang"]],
            condition_source="task_body",
        )
    raw_shape = task_body["original_hidden_states"].shape
    current_task_mask = torch.zeros(
        raw_shape[:2],
        dtype=torch.bool,
        device=task_body["original_hidden_states"].device,
    )
    current_task_mask[0, task_body["selections"][0].positions] = True
    action_condition_mask = task_body["original_attention_mask"].clone()

    example = {"image": sample["image"], "lang": sample["lang"]}
    set_seed(args.seed)
    baseline = model.predict_action(
        [example],
        use_current_task_adapter=False,
    )["normalized_actions"]
    set_seed(args.seed)
    enabled_without_mask = model.predict_action(
        [example],
        use_current_task_adapter=True,
        current_task_mask=None,
    )["normalized_actions"]
    set_seed(args.seed)
    enabled_zero_init = model.predict_action(
        [example],
        use_current_task_adapter=True,
        current_task_mask=current_task_mask,
        action_condition_mask=action_condition_mask,
        return_condition_outputs=True,
        debug_current_task_adapter=True,
    )

    raw = enabled_zero_init["raw_vlm_condition"]
    adapted = enabled_zero_init["adapted_vlm_condition"]
    delta = adapted - raw
    expanded_current = current_task_mask.unsqueeze(-1).expand_as(delta)
    selected_max = float(delta[expanded_current].abs().max().item())
    non_selected_max = float(delta[~expanded_current].abs().max().item())
    action_cross_dim = int(model.action_model.model.config.cross_attention_dim)
    report = {
        "status": "PASS",
        "checkpoint": str(checkpoint),
        "checkpoint_has_adapter_parameters": checkpoint_has_adapter,
        "old_checkpoint_load_succeeded": True,
        "sample_id": record["sample_id"],
        "short_task": sample["lang"],
        "seed": args.seed,
        "adapter_config_enabled": model.current_task_adapter_enabled,
        "adapter_hidden_dim": model.current_task_adapter.hidden_dim,
        "adapter_bottleneck_dim": model.current_task_adapter.bottleneck_dim,
        "adapter_parameter_count": sum(
            parameter.numel()
            for parameter in model.current_task_adapter.parameters()
        ),
        "raw_condition_shape": list(raw.shape),
        "adapted_condition_shape": list(adapted.shape),
        "condition_dtype": str(raw.dtype),
        "current_task_token_count": int(current_task_mask.sum().item()),
        "action_condition_token_count": int(
            action_condition_mask.sum().item()
        ),
        "teacher_cache_hidden_dim": int(config["condition_dim"]),
        "student_condition_hidden_dim": int(raw.shape[-1]),
        "action_cross_attention_dim": action_cross_dim,
        "disabled_vs_enabled_none_max_abs": max_abs(
            baseline,
            enabled_without_mask,
        ),
        "disabled_vs_zero_init_masked_max_abs": max_abs(
            baseline,
            enabled_zero_init["normalized_actions"],
        ),
        "selected_condition_max_abs_delta": selected_max,
        "non_selected_condition_max_abs_delta": non_selected_max,
        "finite_actions": bool(
            np.isfinite(baseline).all()
            and np.isfinite(enabled_without_mask).all()
            and np.isfinite(enabled_zero_init["normalized_actions"]).all()
        ),
    }
    if checkpoint_has_adapter:
        raise ValueError("expected the released checkpoint to predate the Adapter")
    if not (
        report["teacher_cache_hidden_dim"]
        == report["student_condition_hidden_dim"]
        == report["action_cross_attention_dim"]
        == report["adapter_hidden_dim"]
    ):
        raise ValueError("Teacher/Student/Adapter/action-head spaces differ")
    for key in (
        "disabled_vs_enabled_none_max_abs",
        "disabled_vs_zero_init_masked_max_abs",
        "selected_condition_max_abs_delta",
        "non_selected_condition_max_abs_delta",
    ):
        if report[key] != 0.0:
            raise ValueError(f"zero-init regression failed: {key}={report[key]}")
    if not report["finite_actions"]:
        raise ValueError("non-finite action output")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
