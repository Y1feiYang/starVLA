#!/usr/bin/env python3
"""Cheap preflight for consuming a complete Teacher Condition cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.long_task_current_condition_generalization.teacher_condition_cache import (
    TeacherConditionReader,
    collate_teacher_conditions,
    read_jsonl_index,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    records_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index = read_jsonl_index(args.index)
    reader = TeacherConditionReader(args.cache)
    if not index:
        raise ValueError("sample index is empty")
    actual_hash = records_sha256(index)
    expected_hash = reader.manifest["metadata"]["sample_index_sha256"]
    if actual_hash != expected_hash:
        raise ValueError(
            f"cache/sample index hash mismatch: {expected_hash} != {actual_hash}"
        )
    index_ids = [record["sample_id"] for record in index]
    if set(index_ids) != set(reader.sample_ids):
        raise ValueError("cache sample IDs do not exactly match the sample index")

    count = max(1, min(int(args.samples), len(index)))
    positions = sorted(
        {(offset * (len(index) - 1)) // max(1, count - 1) for offset in range(count)}
    )
    records = [reader[index_ids[position]] for position in positions]
    for record in records:
        condition = record["condition"]
        if condition.ndim != 2 or condition.shape[1] != 2048:
            raise ValueError(
                f"unexpected condition shape for {record['sample_id']}: "
                f"{tuple(condition.shape)}"
            )
        if condition.dtype != torch.bfloat16 or not torch.isfinite(condition).all():
            raise ValueError(
                f"unexpected condition dtype/value for {record['sample_id']}: "
                f"{condition.dtype}"
            )
    batch = collate_teacher_conditions(records)
    print(
        json.dumps(
            {
                "status": "PASS",
                "cache_records": len(reader),
                "checked_sample_ids": batch["sample_ids"],
                "padded_condition_shape": list(batch["conditions"].shape),
                "condition_dtype": str(batch["conditions"].dtype),
                "lengths": batch["lengths"].tolist(),
                "sample_index_sha256": actual_hash,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
