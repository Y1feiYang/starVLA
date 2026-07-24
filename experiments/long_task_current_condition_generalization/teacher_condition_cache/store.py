"""Atomic sharded storage and an LRU reader for ragged Teacher Conditions."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from collections.abc import KeysView
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence


def _atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class TeacherConditionWriter:
    def __init__(
        self,
        output_dir: str | Path,
        *,
        metadata: dict,
        shard_size: int = 1000,
    ):
        self.output_dir = Path(output_dir)
        self.shard_dir = self.output_dir / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.output_dir / "manifest.json"
        self.shard_size = int(shard_size)
        self.metadata = metadata
        self.records: list[dict] = []
        self.shards: list[dict] = []
        self.completed_ids: set[str] = set()
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest["metadata"] != metadata:
                raise ValueError("cache metadata mismatch; refusing unsafe resume")
            self.shards = manifest.get("shards", [])
            for shard in self.shards:
                sample_ids = shard.get("sample_ids")
                if sample_ids is None:
                    payload = torch.load(
                        self.output_dir / shard["path"],
                        map_location="cpu",
                        weights_only=False,
                    )
                    sample_ids = [
                        record["sample_id"] for record in payload["records"]
                    ]
                self.completed_ids.update(sample_ids)

    def add(self, record: dict) -> bool:
        if record["sample_id"] in self.completed_ids:
            return False
        self.records.append(record)
        self.completed_ids.add(record["sample_id"])
        if len(self.records) >= self.shard_size:
            self.flush()
        return True

    def flush(self) -> None:
        if not self.records:
            return
        shard_index = len(self.shards)
        name = f"shard-{shard_index:05d}.pt"
        final_path = self.shard_dir / name
        temporary = final_path.with_suffix(".pt.tmp")
        torch.save({"records": self.records}, temporary)
        os.replace(temporary, final_path)
        self.shards.append(
            {
                "path": f"shards/{name}",
                "count": len(self.records),
                "first_sample_id": self.records[0]["sample_id"],
                "last_sample_id": self.records[-1]["sample_id"],
                "sample_ids": [record["sample_id"] for record in self.records],
            }
        )
        self.records = []
        _atomic_json(
            {
                "format_version": 1,
                "complete": False,
                "metadata": self.metadata,
                "record_count": len(self.completed_ids),
                "shards": self.shards,
            },
            self.manifest_path,
        )

    def finalize(self, expected_sample_ids: list[str]) -> dict:
        self.flush()
        expected = set(expected_sample_ids)
        if self.completed_ids != expected:
            missing = sorted(expected - self.completed_ids)[:10]
            extra = sorted(self.completed_ids - expected)[:10]
            raise ValueError(
                f"cache/index mismatch: missing={missing}, extra={extra}"
            )
        manifest = {
            "format_version": 1,
            "complete": True,
            "metadata": self.metadata,
            "record_count": len(self.completed_ids),
            "shards": self.shards,
        }
        _atomic_json(manifest, self.manifest_path)
        success = self.output_dir / "_SUCCESS"
        temporary = success.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "record_count": len(self.completed_ids),
                    "sample_index_sha256": self.metadata["sample_index_sha256"],
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, success)
        return manifest


class TeacherConditionReader:
    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_metadata: dict | None = None,
        max_cached_shards: int = 2,
    ):
        self.cache_dir = Path(cache_dir)
        self.manifest = json.loads(
            (self.cache_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if not self.manifest.get("complete") or not (self.cache_dir / "_SUCCESS").exists():
            raise ValueError("cache is incomplete")
        if expected_metadata is not None and self.manifest["metadata"] != expected_metadata:
            raise ValueError("cache metadata mismatch")
        self.max_cached_shards = int(max_cached_shards)
        self._cache: OrderedDict[int, list[dict]] = OrderedDict()
        self._locations: dict[str, tuple[int, int]] = {}
        for shard_index, shard in enumerate(self.manifest["shards"]):
            sample_ids = shard.get("sample_ids")
            if sample_ids is None:
                raise ValueError("manifest shard is missing sample_ids")
            for offset, sample_id in enumerate(sample_ids):
                if sample_id in self._locations:
                    raise ValueError(f"duplicate sample_id in cache: {sample_id}")
                self._locations[sample_id] = (shard_index, offset)

    def __len__(self) -> int:
        return len(self._locations)

    @property
    def sample_ids(self) -> KeysView[str]:
        """Return a read-only dynamic view of all stable IDs in the cache."""
        return self._locations.keys()

    def _load_shard(self, shard_index: int) -> list[dict]:
        if shard_index in self._cache:
            records = self._cache.pop(shard_index)
            self._cache[shard_index] = records
            return records
        shard = self.manifest["shards"][shard_index]
        records = torch.load(
            self.cache_dir / shard["path"],
            map_location="cpu",
            weights_only=False,
        )["records"]
        self._cache[shard_index] = records
        while len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return records

    def __getitem__(self, sample_id: str) -> dict:
        shard_index, offset = self._locations[sample_id]
        return self._load_shard(shard_index)[offset]


def collate_teacher_conditions(records: list[dict]) -> dict:
    conditions = [record["condition"] for record in records]
    token_ids = [record["token_ids"] for record in records]
    padded_conditions = pad_sequence(conditions, batch_first=True)
    padded_ids = pad_sequence(token_ids, batch_first=True, padding_value=0)
    lengths = torch.tensor([condition.shape[0] for condition in conditions])
    mask = torch.arange(padded_conditions.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    return {
        "sample_ids": [record["sample_id"] for record in records],
        "conditions": padded_conditions,
        "token_ids": padded_ids,
        "attention_mask": mask,
        "lengths": lengths,
    }
