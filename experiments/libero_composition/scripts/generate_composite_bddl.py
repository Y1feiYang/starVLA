#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.libero_composition.libero_composition.bddl_builder import generate_pair_bddl
from experiments.libero_composition.libero_composition.config import PathConfig, load_pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pair-id")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    paths = PathConfig.load(args.paths)
    paths.validate()
    _, pairs = load_pairs(args.config)
    selected = list(pairs.values()) if args.all else [pairs[args.pair_id]]
    template_root = paths.libero_root / "libero/libero/bddl_files/libero_goal"
    output_root = paths.exp_root / "bddl/libero_goal_composite"
    for pair in selected:
        template = template_root / f"{pair.task_a_name}.bddl"
        output = output_root / f"{pair.pair_id}.bddl"
        generate_pair_bddl(template, output, pair)
        print(output)


if __name__ == "__main__":
    main()
