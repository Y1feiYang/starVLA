#!/usr/bin/env python3
"""Run the frozen short-prompt teacher and cache task-body Conditions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from starVLA.model.framework.base_framework import baseframework

from experiments.long_task_current_condition_generalization.teacher_condition_cache.dataset import (
    LiberoGoalFrameLoader,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.hashing import (
    estimate_cache_bytes,
    git_revision,
    require_free_space,
    sha256_file,
    sha256_json,
    sha256_named_files,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    read_jsonl_index,
    records_sha256,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.store import (
    TeacherConditionWriter,
)


TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
]
PROCESSOR_FILES = [
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.json",
]


def batches(records: list[dict], size: int):
    for start in range(0, len(records), size):
        yield records[start : start + size]


def build_metadata(config: dict, records: list[dict], repo_root: Path) -> dict:
    checkpoint = (repo_root / config["checkpoint_path"]).resolve()
    base_vlm = (repo_root / config["base_vlm_path"]).resolve()
    transform_spec = {
        "decoder": "ffmpeg full-episode per-view RGB24 pipe decode",
        "frame_selection": "exact frame_index at dataset fps",
        "view_order": config["image_views"],
        "pil_resize": config["image_size"],
        "pil_resize_resample": "PIL.Image.resize default",
        "random_augmentation": False,
    }
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "processor_sha256": sha256_named_files(base_vlm, PROCESSOR_FILES),
        "tokenizer_sha256": sha256_named_files(base_vlm, TOKENIZER_FILES),
        "image_transform_sha256": sha256_json(transform_spec),
        "image_transform": transform_spec,
        "sample_index_sha256": records_sha256(records),
        "git": git_revision(repo_root),
        "condition_source": config["condition_source"],
        "condition_layer": int(config["condition_layer"]),
        "condition_space": config["condition_space"],
        "condition_dim": int(config["condition_dim"]),
        "projected": bool(config["projected"]),
        "cache_dtype": config["cache_dtype"],
        "encoding_batch_size": int(config["batch_size"]),
        "prompt_source": "checkpoint config datasets.vla_data.CoT_prompt",
        "task_text_source": "LIBERO-Goal meta/tasks.jsonl",
        "teacher_frozen": True,
        "random_augmentation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/long_task_current_condition_generalization/configs/cache.yaml",
    )
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.batch_size is not None:
        config["batch_size"] = int(args.batch_size)
    records = read_jsonl_index(args.index)
    if not records:
        raise ValueError("sample index is empty")
    output = Path(args.output)

    metadata = build_metadata(config, records, repo_root)
    estimate = estimate_cache_bytes(
        len(records),
        int(config["condition_dim"]),
        mean_tokens=8.0,
    )
    disk = require_free_space(output, estimate)
    writer = TeacherConditionWriter(
        output,
        metadata=metadata,
        shard_size=int(config["shard_size"]),
    )
    expected_ids = [record["sample_id"] for record in records]
    if writer.completed_ids == set(expected_ids):
        manifest = writer.finalize(expected_ids)
        run = {
            "elapsed_seconds": 0.0,
            "processed": 0,
            "resumed_records": len(records),
            "record_count": manifest["record_count"],
            "disk_guard": disk,
            "metadata": metadata,
        }
        (output / "cache_run.json").write_text(
            json.dumps(run, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(run, ensure_ascii=False, indent=2))
        return

    checkpoint = (repo_root / config["checkpoint_path"]).resolve()
    started = time.time()
    teacher = baseframework.from_pretrained(str(checkpoint))
    teacher.requires_grad_(False)
    teacher.eval()
    dtype = torch.bfloat16 if config["cache_dtype"] == "bfloat16" else torch.float16
    teacher = teacher.to(dtype=dtype, device=args.device)
    trainable = [name for name, parameter in teacher.named_parameters() if parameter.requires_grad]
    if trainable:
        raise ValueError(f"teacher has trainable parameters: {trainable[:10]}")
    if teacher.training:
        raise ValueError("teacher must be in eval mode")

    loader = LiberoGoalFrameLoader(
        config["dataset_root"], image_size=tuple(config["image_size"])
    )
    processed = 0
    skipped = 0
    next_progress_report = 1000
    with torch.inference_mode():
        for batch_records in batches(records, int(config["batch_size"])):
            pending = [
                record
                for record in batch_records
                if record["sample_id"] not in writer.completed_ids
            ]
            skipped += len(batch_records) - len(pending)
            if not pending:
                continue
            samples = [loader.load(record) for record in pending]
            encoded = teacher.encode_action_condition(
                images=[sample["image"] for sample in samples],
                instructions=[sample["lang"] for sample in samples],
                condition_source="task_body",
            )
            for index, source in enumerate(pending):
                selection = encoded["selections"][index]
                condition = selection.hidden_states.detach().to(
                    device="cpu", dtype=dtype
                ).contiguous()
                token_ids = selection.token_ids.detach().to(
                    device="cpu", dtype=torch.long
                ).contiguous()
                if condition.ndim != 2 or condition.shape[1] != int(config["condition_dim"]):
                    raise ValueError(f"unexpected condition shape: {tuple(condition.shape)}")
                if not torch.isfinite(condition.float()).all():
                    raise ValueError(f"non-finite condition for {source['sample_id']}")
                writer.add(
                    {
                        "sample_id": source["sample_id"],
                        "sample_index": int(source["sample_index"]),
                        "task_index": int(source["task_index"]),
                        "task": source["task"],
                        "episode_index": int(source["episode_index"]),
                        "frame_index": int(source["frame_index"]),
                        "token_ids": token_ids,
                        "condition": condition,
                        "decoded_text": selection.decoded_text,
                    }
                )
                processed += 1
            if processed >= next_progress_report or processed + skipped == len(records):
                print(
                    json.dumps(
                        {
                            "processed": processed,
                            "skipped": skipped,
                            "total": len(records),
                        }
                    ),
                    flush=True,
                )
                next_progress_report = ((processed // 1000) + 1) * 1000
    manifest = writer.finalize(expected_ids)
    run = {
        "elapsed_seconds": time.time() - started,
        "processed": processed,
        "resumed_records": skipped,
        "record_count": manifest["record_count"],
        "disk_guard": disk,
        "metadata": metadata,
    }
    (output / "cache_run.json").write_text(
        json.dumps(run, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
