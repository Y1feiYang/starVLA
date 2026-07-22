#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.libero_composition.libero_composition.config import PathConfig
from experiments.libero_composition.libero_composition.state_store import configure_libero


def main() -> None:
    parser = argparse.ArgumentParser(description="List the pinned LIBERO-Goal tasks.")
    parser.add_argument("--paths", required=True)
    args = parser.parse_args()

    paths = PathConfig.load(args.paths)
    paths.validate()
    configure_libero(paths)

    from libero.libero import benchmark
    from libero.libero.utils import get_libero_path

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    bddl_root = Path(get_libero_path("bddl_files"))
    print("id\tname\tlanguage\tbddl")
    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        bddl = bddl_root / task.problem_folder / task.bddl_file
        print(f"{task_id}\t{task.name}\t{task.language}\t{bddl}")


if __name__ == "__main__":
    main()
