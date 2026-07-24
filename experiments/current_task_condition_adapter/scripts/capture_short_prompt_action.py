#!/usr/bin/env python3
"""Capture one deterministic short-prompt action for cross-version comparison."""

from __future__ import annotations

import argparse
import hashlib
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

    repo_root = Path.cwd()
    config = yaml.safe_load(
        Path(args.cache_config).read_text(encoding="utf-8")
    )
    record = read_jsonl_index(args.index)[0]
    sample = LiberoGoalFrameLoader(
        config["dataset_root"],
        image_size=tuple(config["image_size"]),
    ).load(record)
    checkpoint = (repo_root / config["checkpoint_path"]).resolve()
    model = baseframework.from_pretrained(str(checkpoint))
    model.requires_grad_(False).eval()
    model = model.to(device=args.device, dtype=torch.bfloat16)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    actions = model.predict_action(
        [{"image": sample["image"], "lang": sample["lang"]}]
    )["normalized_actions"]
    contiguous = np.ascontiguousarray(actions)
    report = {
        "sample_id": record["sample_id"],
        "short_task": sample["lang"],
        "seed": args.seed,
        "shape": list(actions.shape),
        "dtype": str(actions.dtype),
        "finite": bool(np.isfinite(actions).all()),
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        "actions": actions.tolist(),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "actions"}, indent=2))


if __name__ == "__main__":
    main()
