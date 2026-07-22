#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.libero_composition.libero_composition.config import condition_video_group


VIDEO_FIELDS = ("video_agentview", "video_wrist")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def group_run_videos(run_dir: Path) -> dict[str, int]:
    run_dir = run_dir.resolve()
    episode_path = run_dir / "episodes.jsonl"
    rows = [
        json.loads(line)
        for line in episode_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    moves: list[tuple[Path, Path]] = []
    counts: Counter[str] = Counter()

    for row in rows:
        group = condition_video_group(row["condition"])
        for field in VIDEO_FIELDS:
            source = Path(row[field]).resolve()
            destination = run_dir / "videos" / group / source.name
            videos_root = (run_dir / "videos").resolve()
            if source.parent != videos_root and source.parent != destination.parent.resolve():
                raise ValueError(f"Video path is outside the expected run layout: {source}")
            if source != destination:
                if source.exists() and destination.exists():
                    raise FileExistsError(f"Refusing to overwrite {destination}")
                if not source.exists() and not destination.exists():
                    raise FileNotFoundError(f"Missing both source and destination for {source.name}")
                if source.exists():
                    moves.append((source, destination))
            row[field] = str(destination)
            counts[group] += 1

    backup = run_dir / "logs" / "episodes.pre_video_grouping.jsonl"
    if moves and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(episode_path, backup)

    for source, destination in moves:
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)

    _write_jsonl(episode_path, rows)
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "episode_count": len(rows),
        "video_count": sum(counts.values()),
        "group_counts": dict(sorted(counts.items())),
        "moved_this_invocation": len(moves),
        "episode_backup": str(backup) if backup.exists() else None,
    }
    manifest_path = run_dir / "videos" / "grouping_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Group run videos into C1-C8 directories.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    counts = group_run_videos(Path(args.run_dir))
    print(json.dumps(dict(sorted(counts.items())), sort_keys=True))


if __name__ == "__main__":
    main()
