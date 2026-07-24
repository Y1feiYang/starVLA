"""Training-time join and collation helpers for cached Teacher Conditions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from .index import read_jsonl_index, records_sha256
from .store import TeacherConditionReader, collate_teacher_conditions


_TEACHER_SAMPLE_KEYS = {
    "teacher_condition",
    "teacher_token_ids",
    "teacher_sample_id",
    "teacher_task_index",
    "teacher_episode_index",
    "teacher_frame_index",
}


class IndexedTeacherConditionDataset(Dataset):
    """Join a deterministic LeRobot single dataset with the offline cache.

    The cache index contains only frames that have a complete action horizon.
    Each index record is mapped back to the wrapped dataset through its
    ``all_steps`` ``(episode_index, frame_index)`` locator.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        *,
        sample_index_path: str | Path,
        cache_dir: str | Path,
        verify_language: bool = True,
        max_cached_shards: int = 2,
    ):
        if not hasattr(base_dataset, "all_steps"):
            raise TypeError("base_dataset must expose all_steps")
        self.base_dataset = base_dataset
        self.sample_index_path = Path(sample_index_path)
        self.cache_dir = Path(cache_dir)
        self.verify_language = bool(verify_language)
        self.max_cached_shards = int(max_cached_shards)
        self.records = read_jsonl_index(self.sample_index_path)

        base_locations: dict[tuple[int, int], int] = {}
        for dataset_index, location in enumerate(base_dataset.all_steps):
            key = (int(location[0]), int(location[1]))
            if key in base_locations:
                raise ValueError(f"duplicate base dataset location: {key}")
            base_locations[key] = dataset_index

        self._base_indices: list[int] = []
        expected_ids: list[str] = []
        for record in self.records:
            key = (int(record["episode_index"]), int(record["frame_index"]))
            if key not in base_locations:
                raise ValueError(
                    f"index sample is absent from base dataset: {record['sample_id']}"
                )
            self._base_indices.append(base_locations[key])
            expected_ids.append(record["sample_id"])

        reader = TeacherConditionReader(
            self.cache_dir,
            max_cached_shards=self.max_cached_shards,
        )
        manifest_hash = reader.manifest["metadata"].get("sample_index_sha256")
        actual_hash = records_sha256(self.records)
        if manifest_hash != actual_hash:
            raise ValueError(
                "cache/sample index hash mismatch: "
                f"manifest={manifest_hash}, actual={actual_hash}"
            )
        if set(reader.sample_ids) != set(expected_ids):
            raise ValueError("cache sample IDs do not exactly match the sample index")
        self._reader: TeacherConditionReader | None = reader

    def __len__(self) -> int:
        return len(self.records)

    def _get_reader(self) -> TeacherConditionReader:
        if self._reader is None:
            self._reader = TeacherConditionReader(
                self.cache_dir,
                max_cached_shards=self.max_cached_shards,
            )
        return self._reader

    def __getstate__(self) -> dict[str, Any]:
        """Let every DataLoader worker own its shard LRU instead of sharing it."""
        state = self.__dict__.copy()
        state["_reader"] = None
        return state

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        sample = dict(self.base_dataset[self._base_indices[index]])
        if self.verify_language and sample.get("lang") != record["task"]:
            raise ValueError(
                f"language mismatch for {record['sample_id']}: "
                f"dataset={sample.get('lang')!r}, index={record['task']!r}"
            )
        teacher = self._get_reader()[record["sample_id"]]
        sample.update(
            {
                "teacher_condition": teacher["condition"],
                "teacher_token_ids": teacher["token_ids"],
                "teacher_sample_id": record["sample_id"],
                "teacher_task_index": int(record["task_index"]),
                "teacher_episode_index": int(record["episode_index"]),
                "teacher_frame_index": int(record["frame_index"]),
            }
        )
        return sample


def collate_teacher_augmented_samples(samples: Sequence[dict]) -> dict:
    """Split model examples from padded, namespaced teacher supervision."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    teacher_records = [
        {
            "sample_id": sample["teacher_sample_id"],
            "condition": sample["teacher_condition"],
            "token_ids": sample["teacher_token_ids"],
        }
        for sample in samples
    ]
    examples = [
        {key: value for key, value in sample.items() if key not in _TEACHER_SAMPLE_KEYS}
        for sample in samples
    ]
    return {
        "examples": examples,
        "teacher": collate_teacher_conditions(teacher_records),
    }


def masked_condition_mse(
    student_conditions: torch.Tensor,
    teacher_batch: dict,
) -> torch.Tensor:
    """Compute token-masked MSE in float32 without silently aligning/truncating."""
    teacher_conditions = teacher_batch["conditions"].to(
        device=student_conditions.device,
        dtype=torch.float32,
        non_blocking=True,
    )
    attention_mask = teacher_batch["attention_mask"].to(
        device=student_conditions.device,
        dtype=torch.bool,
        non_blocking=True,
    )
    student_conditions = student_conditions.to(dtype=torch.float32)
    if student_conditions.shape != teacher_conditions.shape:
        raise ValueError(
            "student/teacher condition shape mismatch: "
            f"{tuple(student_conditions.shape)} != {tuple(teacher_conditions.shape)}"
        )
    if attention_mask.shape != student_conditions.shape[:2]:
        raise ValueError(
            "attention mask shape mismatch: "
            f"{tuple(attention_mask.shape)} != {tuple(student_conditions.shape[:2])}"
        )
    token_mse = (student_conditions - teacher_conditions).square().mean(dim=-1)
    return (token_mse * attention_mask).sum() / attention_mask.sum().clamp_min(1)
