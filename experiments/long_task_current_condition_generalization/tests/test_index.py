import json
from collections import Counter

from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    build_sample_index,
    records_sha256,
    select_small_index,
    write_jsonl_index,
)


def write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_index_excludes_incomplete_action_chunks_and_is_stable(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(
        json.dumps(
            {
                "chunks_size": 1000,
                "data_path": "data/{episode_chunk}/{episode_index}.parquet",
                "video_path": "videos/{episode_chunk}/{video_key}/{episode_index}.mp4",
            }
        ),
        encoding="utf-8",
    )
    write_jsonl(
        tmp_path / "meta/tasks.jsonl",
        [
            {"task_index": 0, "task": "task zero"},
            {"task_index": 1, "task": "task one"},
        ],
    )
    write_jsonl(
        tmp_path / "meta/episodes.jsonl",
        [
            {"episode_index": 1, "tasks": ["task one"], "length": 10},
            {"episode_index": 0, "tasks": ["task zero"], "length": 9},
        ],
    )
    first = build_sample_index(tmp_path, action_horizon=8)
    second = build_sample_index(tmp_path, action_horizon=8)
    assert len(first) == (9 - 7) + (10 - 7)
    assert first == second
    assert records_sha256(first) == records_sha256(second)
    assert first[0]["sample_id"].endswith("episode_000000/frame_000000")
    assert first[-1]["frame_index"] == 2


def test_small_index_covers_tasks_and_distinct_episodes(tmp_path):
    records = []
    for task in range(2):
        for episode in range(3):
            for frame in range(4):
                records.append(
                    {
                        "sample_id": f"{task}/{episode}/{frame}",
                        "sample_index": len(records),
                        "task_index": task,
                        "episode_index": task * 10 + episode,
                        "frame_index": frame,
                    }
                )
    small = select_small_index(records, 2)
    assert Counter(record["task_index"] for record in small) == {0: 2, 1: 2}
    assert len({record["episode_index"] for record in small}) == 4
    metadata = write_jsonl_index(small, tmp_path / "index.jsonl")
    assert metadata["count"] == 4
    assert metadata["sha256"] == records_sha256(small)
