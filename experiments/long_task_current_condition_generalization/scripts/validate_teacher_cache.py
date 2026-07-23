#!/usr/bin/env python3
"""Validate cache coverage, decode, reproducibility and prompt diagnostics."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
import yaml

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.VLM4A.task_condition import select_task_body

from experiments.long_task_current_condition_generalization.teacher_condition_cache.dataset import (
    LiberoGoalFrameLoader,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    read_jsonl_index,
    records_sha256,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.store import (
    TeacherConditionReader,
    collate_teacher_conditions,
)


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def structured_prompt(task: str) -> str:
    return (
        "<LONG_TASK>\n"
        "Task 1: Put the bowl on the plate.\n"
        "Task 2: Turn on the stove.\n"
        "</LONG_TASK>\n"
        "<CURRENT_TASK>\n"
        f"{task}\n"
        "</CURRENT_TASK>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/long_task_current_condition_generalization/configs/cache.yaml",
    )
    parser.add_argument("--index", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--recompute-count", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    index = read_jsonl_index(args.index)
    reader = TeacherConditionReader(args.cache, max_cached_shards=2)
    expected_ids = [record["sample_id"] for record in index]
    cached_ids = set(reader._locations)
    if set(expected_ids) != cached_ids:
        raise ValueError("cache coverage does not exactly match index")
    if reader.manifest["metadata"]["sample_index_sha256"] != records_sha256(index):
        raise ValueError("sample index hash mismatch")

    expected_distribution = Counter(int(record["task_index"]) for record in index)
    cached_distribution = Counter(
        int(reader[sample_id]["task_index"]) for sample_id in expected_ids
    )
    if expected_distribution != cached_distribution:
        raise ValueError("cached task distribution mismatch")

    decoded_checks = defaultdict(int)
    lengths = []
    for sample_id in expected_ids:
        record = reader[sample_id]
        condition = record["condition"]
        token_ids = record["token_ids"]
        if condition.ndim != 2 or condition.shape[1] != int(config["condition_dim"]):
            raise ValueError(f"bad condition shape for {sample_id}: {condition.shape}")
        if condition.shape[0] != token_ids.numel() or condition.shape[0] == 0:
            raise ValueError(f"token/condition length mismatch for {sample_id}")
        if not torch.isfinite(condition.float()).all():
            raise ValueError(f"non-finite condition for {sample_id}")
        if record["decoded_text"].strip() != record["task"].strip():
            raise ValueError(f"decode mismatch for {sample_id}")
        decoded_checks[int(record["task_index"])] += 1
        lengths.append(int(condition.shape[0]))
    minimum_decode = min(decoded_checks.values())
    if minimum_decode < min(10, min(expected_distribution.values())):
        raise ValueError("fewer than 10 decode checks per task")

    sample_batch = collate_teacher_conditions(
        [reader[sample_id] for sample_id in expected_ids[: min(8, len(expected_ids))]]
    )
    if sample_batch["conditions"].shape[:2] != sample_batch["attention_mask"].shape:
        raise ValueError("batch padding mask shape mismatch")

    rng = random.Random(int(config["seed"]))
    recompute_count = min(int(args.recompute_count), len(index))
    selected = rng.sample(index, recompute_count)
    selected_ids = {record["sample_id"] for record in selected}
    encoding_batch_size = int(
        reader.manifest["metadata"]["encoding_batch_size"]
    )
    index_positions = {
        record["sample_id"]: position for position, record in enumerate(index)
    }
    batch_starts = sorted(
        {
            (index_positions[record["sample_id"]] // encoding_batch_size)
            * encoding_batch_size
            for record in selected
        }
    )
    checkpoint = (repo_root / config["checkpoint_path"]).resolve()
    teacher = baseframework.from_pretrained(str(checkpoint))
    teacher.requires_grad_(False).eval()
    teacher = teacher.to(device=args.device, dtype=torch.bfloat16)
    if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
        raise ValueError("teacher is not frozen/eval")
    loader = LiberoGoalFrameLoader(
        config["dataset_root"], image_size=tuple(config["image_size"])
    )
    max_abs_diffs = []
    with torch.inference_mode():
        for batch_start in batch_starts:
            batch_records = index[
                batch_start : batch_start + encoding_batch_size
            ]
            samples = [loader.load(record) for record in batch_records]
            encoded = teacher.encode_action_condition(
                images=[sample["image"] for sample in samples],
                instructions=[sample["lang"] for sample in samples],
                condition_source="task_body",
            )
            for index_in_batch, source in enumerate(batch_records):
                if source["sample_id"] not in selected_ids:
                    continue
                cached = reader[source["sample_id"]]
                current = encoded["selections"][index_in_batch]
                current_condition = current.hidden_states.detach().to(
                    device="cpu", dtype=cached["condition"].dtype
                )
                if not torch.equal(current.token_ids.cpu(), cached["token_ids"]):
                    raise ValueError(f"recomputed token mismatch: {source['sample_id']}")
                difference = (
                    current_condition.float() - cached["condition"].float()
                ).abs()
                max_abs_diffs.append(float(difference.max().item()))

    # Visual-token invariance and teacher/student task-token alignment.
    tasks = {}
    for record in index:
        tasks.setdefault(int(record["task_index"]), record)
    visual_diagnostics = []
    tokenizer = teacher.qwen_vl_interface.processor.tokenizer
    for task_index, source in sorted(tasks.items()):
        sample = loader.load(source)
        short_inputs, short_meta = (
            teacher.qwen_vl_interface.build_qwenvl_inputs_with_prompt_metadata(
                images=[sample["image"]], instructions=[source["task"]]
            )
        )
        long_instruction = structured_prompt(source["task"])
        long_inputs, long_meta = (
            teacher.qwen_vl_interface.build_qwenvl_inputs_with_prompt_metadata(
                images=[sample["image"]], instructions=[long_instruction]
            )
        )
        short_positions = torch.nonzero(
            short_inputs["input_ids"][0].eq(teacher.image_token_id),
            as_tuple=False,
        ).flatten()
        long_positions = torch.nonzero(
            long_inputs["input_ids"][0].eq(teacher.image_token_id),
            as_tuple=False,
        ).flatten()
        rendered_long = long_meta[0]["rendered_text"]
        task_start = rendered_long.find(source["task"])
        student_selection = select_task_body(
            tokenizer=tokenizer,
            rendered_text=rendered_long,
            instruction=source["task"],
            instruction_char_span=(task_start, task_start + len(source["task"])),
            final_input_ids=long_inputs["input_ids"][0],
            final_attention_mask=long_inputs["attention_mask"][0],
            hidden_states=torch.zeros(
                long_inputs["input_ids"].shape[1],
                1,
                device=long_inputs["input_ids"].device,
            ),
            image_token_id=teacher.image_token_id,
        )
        teacher_ids = reader[source["sample_id"]]["token_ids"]
        aligned = torch.equal(student_selection.token_ids.cpu(), teacher_ids)
        same_visual_positions = torch.equal(
            short_positions.cpu(), long_positions.cpu()
        )
        if not same_visual_positions:
            raise ValueError(
                f"visual token positions changed for task {task_index}"
            )
        visual_diagnostics.append(
            {
                "task_index": task_index,
                "short_sequence_length": int(short_inputs["input_ids"].shape[1]),
                "structured_sequence_length": int(long_inputs["input_ids"].shape[1]),
                "short_visual_tokens": int(short_positions.numel()),
                "structured_visual_tokens": int(long_positions.numel()),
                "same_visual_positions": same_visual_positions,
                "teacher_student_task_token_ids_equal": aligned,
                "teacher_task_token_ids": teacher_ids.tolist(),
                "student_task_token_ids": student_selection.token_ids.cpu().tolist(),
                "teacher_task_token_count": int(teacher_ids.numel()),
                "student_task_token_count": int(
                    student_selection.token_ids.numel()
                ),
                "student_task_decoded": student_selection.decoded_text,
            }
        )

    result = {
        "status": "passed",
        "coverage": {
            "index_count": len(index),
            "cache_count": len(reader),
            "exact_sample_id_match": True,
            "task_distribution": {
                str(key): value for key, value in sorted(cached_distribution.items())
            },
        },
        "condition": {
            "dim": int(config["condition_dim"]),
            "dtype": str(reader[expected_ids[0]]["condition"].dtype),
            "min_tokens": min(lengths),
            "max_tokens": max(lengths),
            "mean_tokens": sum(lengths) / len(lengths),
            "all_finite": True,
        },
        "decode_checks_per_task": {
            str(key): value for key, value in sorted(decoded_checks.items())
        },
        "recompute": {
            "count": recompute_count,
            "encoded_records_in_original_batches": sum(
                min(encoding_batch_size, len(index) - batch_start)
                for batch_start in batch_starts
            ),
            "encoding_batch_size": encoding_batch_size,
            "max_abs_diff": max(max_abs_diffs, default=0.0),
            "all_token_ids_equal": True,
        },
        "teacher_eval": not teacher.training,
        "teacher_trainable_parameter_count": 0,
        "batch_padding_check": {
            "condition_shape": list(sample_batch["conditions"].shape),
            "mask_shape": list(sample_batch["attention_mask"].shape),
        },
        "prompt_diagnostics": visual_diagnostics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
