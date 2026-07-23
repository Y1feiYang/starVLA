import json

import pytest
import torch

from experiments.long_task_current_condition_generalization.teacher_condition_cache.store import (
    TeacherConditionReader,
    TeacherConditionWriter,
    collate_teacher_conditions,
)


def record(index, length):
    return {
        "sample_id": f"sample-{index}",
        "token_ids": torch.arange(length),
        "condition": torch.full((length, 4), float(index)),
    }


def test_atomic_shards_resume_lru_and_padding(tmp_path):
    metadata = {"sample_index_sha256": "abc", "condition_dim": 4}
    writer = TeacherConditionWriter(tmp_path, metadata=metadata, shard_size=2)
    for item in [record(0, 2), record(1, 3), record(2, 1)]:
        assert writer.add(item)
    manifest = writer.finalize(["sample-0", "sample-1", "sample-2"])
    assert manifest["complete"]
    assert len(manifest["shards"]) == 2
    assert (tmp_path / "_SUCCESS").exists()

    resumed = TeacherConditionWriter(tmp_path, metadata=metadata, shard_size=2)
    assert not resumed.add(record(1, 3))
    reader = TeacherConditionReader(tmp_path, expected_metadata=metadata, max_cached_shards=1)
    assert len(reader) == 3
    first = reader["sample-0"]
    third = reader["sample-2"]
    assert first["condition"].shape == (2, 4)
    assert third["condition"].shape == (1, 4)
    assert len(reader._cache) == 1

    batch = collate_teacher_conditions([first, third])
    assert batch["conditions"].shape == (2, 2, 4)
    assert batch["attention_mask"].tolist() == [[True, True], [True, False]]


def test_metadata_mismatch_refuses_resume(tmp_path):
    metadata = {"sample_index_sha256": "abc"}
    writer = TeacherConditionWriter(tmp_path, metadata=metadata, shard_size=1)
    writer.add(record(0, 1))
    writer.finalize(["sample-0"])
    with pytest.raises(ValueError, match="metadata mismatch"):
        TeacherConditionWriter(
            tmp_path,
            metadata={"sample_index_sha256": "different"},
            shard_size=1,
        )


def test_reader_rejects_incomplete_cache(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"complete": False, "metadata": {}, "shards": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete"):
        TeacherConditionReader(tmp_path)
