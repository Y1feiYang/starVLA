import pickle

import pytest
import torch

from experiments.long_task_current_condition_generalization.teacher_condition_cache.index import (
    make_libero_goal_sample_id,
    records_sha256,
    write_jsonl_index,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.store import (
    TeacherConditionWriter,
)
from experiments.long_task_current_condition_generalization.teacher_condition_cache.training import (
    IndexedTeacherConditionDataset,
    collate_teacher_augmented_samples,
    masked_condition_mse,
)


class FakeLeRobotDataset:
    def __init__(self, language="put the bowl on the plate"):
        self.all_steps = [(3, frame) for frame in range(10)]
        self.language = language

    def __getitem__(self, index):
        episode, frame = self.all_steps[index]
        return {
            "action": torch.tensor([frame]),
            "image": [f"image-{frame}"],
            "lang": self.language,
            "robot_tag": "libero",
            "episode": episode,
        }


def make_record(frame):
    return {
        "sample_id": make_libero_goal_sample_id(0, 3, frame),
        "sample_index": frame,
        "task_index": 0,
        "task": "put the bowl on the plate",
        "episode_index": 3,
        "frame_index": frame,
    }


def build_cache(cache_dir, records):
    metadata = {
        "sample_index_sha256": records_sha256(records),
        "condition_dim": 4,
    }
    writer = TeacherConditionWriter(cache_dir, metadata=metadata, shard_size=1)
    for record in records:
        frame = record["frame_index"]
        writer.add(
            {
                "sample_id": record["sample_id"],
                "token_ids": torch.arange(frame + 1),
                "condition": torch.full((frame + 1, 4), float(frame)),
            }
        )
    writer.finalize([record["sample_id"] for record in records])


def test_stable_sample_id():
    assert (
        make_libero_goal_sample_id(7, 12, 34)
        == "libero_goal/task_07/episode_000012/frame_000034"
    )


def test_indexed_join_filters_steps_and_collates(tmp_path):
    records = [make_record(0), make_record(2)]
    index_path = tmp_path / "index.jsonl"
    write_jsonl_index(records, index_path)
    build_cache(tmp_path / "cache", records)

    dataset = IndexedTeacherConditionDataset(
        FakeLeRobotDataset(),
        sample_index_path=index_path,
        cache_dir=tmp_path / "cache",
    )
    assert len(dataset) == 2
    assert dataset[1]["action"].item() == 2
    assert dataset[1]["teacher_condition"].shape == (3, 4)
    assert dataset[1]["teacher_sample_id"].endswith("frame_000002")

    batch = collate_teacher_augmented_samples([dataset[0], dataset[1]])
    assert len(batch["examples"]) == 2
    assert "teacher_condition" not in batch["examples"][0]
    assert batch["teacher"]["conditions"].shape == (2, 3, 4)
    assert batch["teacher"]["attention_mask"].tolist() == [
        [True, False, False],
        [True, True, True],
    ]

    teacher = batch["teacher"]["conditions"].float()
    assert masked_condition_mse(teacher, batch["teacher"]).item() == 0.0
    changed_padding = teacher.clone()
    changed_padding[0, 1:] = 1000
    assert masked_condition_mse(changed_padding, batch["teacher"]).item() == 0.0


def test_dataset_reopens_reader_after_worker_pickle(tmp_path):
    records = [make_record(0)]
    index_path = tmp_path / "index.jsonl"
    write_jsonl_index(records, index_path)
    build_cache(tmp_path / "cache", records)
    dataset = IndexedTeacherConditionDataset(
        FakeLeRobotDataset(),
        sample_index_path=index_path,
        cache_dir=tmp_path / "cache",
    )
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored._reader is None
    assert restored[0]["teacher_condition"].shape == (1, 4)


def test_join_rejects_hash_language_and_shape_mismatch(tmp_path):
    records = [make_record(0)]
    index_path = tmp_path / "index.jsonl"
    write_jsonl_index(records, index_path)
    build_cache(tmp_path / "cache", records)

    changed = [dict(records[0], task="different")]
    changed_path = tmp_path / "changed.jsonl"
    write_jsonl_index(changed, changed_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        IndexedTeacherConditionDataset(
            FakeLeRobotDataset(),
            sample_index_path=changed_path,
            cache_dir=tmp_path / "cache",
        )

    dataset = IndexedTeacherConditionDataset(
        FakeLeRobotDataset(),
        sample_index_path=index_path,
        cache_dir=tmp_path / "cache",
    )
    dataset.base_dataset = FakeLeRobotDataset(language="wrong task")
    with pytest.raises(ValueError, match="language mismatch"):
        dataset[0]
    dataset.base_dataset = FakeLeRobotDataset()
    with pytest.raises(ValueError, match="shape mismatch"):
        masked_condition_mse(
            torch.zeros(1, 2, 4),
            collate_teacher_augmented_samples([dataset[0]])["teacher"],
        )
