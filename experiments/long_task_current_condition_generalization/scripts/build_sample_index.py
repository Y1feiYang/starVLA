#!/usr/bin/env python3
"""Build full and stratified-small stable sample indexes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    build_sample_index,
    select_small_index,
    write_jsonl_index,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/long_task_current_condition_generalization/configs/cache.yaml",
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output_root = Path(config["output_root"])
    index_dir = output_root / "indexes"
    records = build_sample_index(
        config["dataset_root"], action_horizon=int(config["action_horizon"])
    )
    small = select_small_index(records, int(config["small_samples_per_task"]))
    payload = {
        "full": write_jsonl_index(records, index_dir / "libero_goal_full.jsonl"),
        "small": write_jsonl_index(small, index_dir / "libero_goal_small.jsonl"),
    }
    metadata_path = index_dir / "index_metadata.json"
    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
