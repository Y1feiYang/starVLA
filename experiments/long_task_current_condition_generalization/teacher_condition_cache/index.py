"""Stable sample indexing for LIBERO-Goal Teacher Condition caching."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


def canonical_json(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def records_sha256(records: Iterable[dict]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(canonical_json(record).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_libero_goal_sample_id(
    task_index: int,
    episode_index: int,
    frame_index: int,
) -> str:
    """Build the stable join key shared by the index, cache and training data."""
    return (
        f"libero_goal/task_{int(task_index):02d}/"
        f"episode_{int(episode_index):06d}/frame_{int(frame_index):06d}"
    )


def build_sample_index(dataset_root: str | Path, action_horizon: int = 8) -> list[dict]:
    """Return every frame with a complete future action chunk.

    Records are ordered by ``episode_index`` then ``frame_index`` and can be
    reconstructed from metadata without decoding video or loading actions.
    """
    root = Path(dataset_root).resolve()
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    tasks = {
        int(item["task_index"]): item["task"]
        for item in _read_jsonl(root / "meta/tasks.jsonl")
    }
    task_to_index = {text: index for index, text in tasks.items()}
    episodes = _read_jsonl(root / "meta/episodes.jsonl")
    records: list[dict] = []
    global_sample_index = 0
    for episode in sorted(episodes, key=lambda item: int(item["episode_index"])):
        episode_index = int(episode["episode_index"])
        length = int(episode["length"])
        episode_tasks = episode.get("tasks", [])
        if len(episode_tasks) != 1 or episode_tasks[0] not in task_to_index:
            raise ValueError(
                f"episode {episode_index} must map to exactly one known task"
            )
        task = episode_tasks[0]
        task_index = task_to_index[task]
        valid_length = max(0, length - int(action_horizon) + 1)
        chunk = episode_index // int(info["chunks_size"])
        parquet_rel = info["data_path"].format(
            episode_chunk=chunk, episode_index=episode_index
        )
        video_rel = {
            "primary_image": info["video_path"].format(
                episode_chunk=chunk,
                episode_index=episode_index,
                video_key="observation.images.image",
            ),
            "wrist_image": info["video_path"].format(
                episode_chunk=chunk,
                episode_index=episode_index,
                video_key="observation.images.wrist_image",
            ),
        }
        for frame_index in range(valid_length):
            sample_id = make_libero_goal_sample_id(
                task_index,
                episode_index,
                frame_index,
            )
            records.append(
                {
                    "sample_id": sample_id,
                    "sample_index": global_sample_index,
                    "task_index": task_index,
                    "task": task,
                    "episode_index": episode_index,
                    "frame_index": frame_index,
                    "episode_length": length,
                    "action_horizon": int(action_horizon),
                    "parquet_path": parquet_rel,
                    "video_paths": video_rel,
                }
            )
            global_sample_index += 1
    return records


def select_small_index(records: list[dict], samples_per_task: int) -> list[dict]:
    """Select deterministic coverage across distinct episodes for every task."""
    by_task_episode: dict[int, dict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        by_task_episode[int(record["task_index"])][
            int(record["episode_index"])
        ].append(record)

    selected: list[dict] = []
    for task_index in sorted(by_task_episode):
        episodes = by_task_episode[task_index]
        candidates: list[dict] = []
        for episode_index in sorted(episodes):
            episode_records = episodes[episode_index]
            candidates.append(episode_records[len(episode_records) // 2])
            if len(candidates) == samples_per_task:
                break
        if len(candidates) != samples_per_task:
            raise ValueError(
                f"task {task_index} has only {len(candidates)} usable episodes"
            )
        selected.extend(candidates)
    return sorted(selected, key=lambda record: int(record["sample_index"]))


def write_jsonl_index(records: list[dict], path: str | Path) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(canonical_json(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    distribution = Counter(int(record["task_index"]) for record in records)
    return {
        "path": str(path),
        "count": len(records),
        "sha256": records_sha256(records),
        "task_distribution": {
            str(index): count for index, count in sorted(distribution.items())
        },
    }


def read_jsonl_index(path: str | Path) -> list[dict]:
    return _read_jsonl(Path(path))
