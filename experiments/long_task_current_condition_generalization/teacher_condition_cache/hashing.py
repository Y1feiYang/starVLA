"""Reproducibility hashes and disk-size guards."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: str | Path) -> str:
    root = Path(path).resolve()
    digest = hashlib.sha256()
    for file_path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = file_path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(file_path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def sha256_named_files(path: str | Path, names: list[str]) -> str:
    root = Path(path).resolve()
    digest = hashlib.sha256()
    found = 0
    for name in sorted(names):
        file_path = root / name
        if not file_path.is_file():
            continue
        found += 1
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(file_path).encode("ascii"))
        digest.update(b"\n")
    if not found:
        raise FileNotFoundError(f"none of the requested files exist under {root}")
    return digest.hexdigest()


def sha256_json(value) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def git_revision(repo_root: str | Path) -> dict:
    root = str(Path(repo_root).resolve())
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ).strip()
    )
    return {"commit": commit, "dirty": dirty}


def estimate_cache_bytes(
    sample_count: int,
    condition_dim: int,
    mean_tokens: float,
    bytes_per_value: int = 2,
    overhead_ratio: float = 1.25,
) -> int:
    raw = sample_count * mean_tokens * condition_dim * bytes_per_value
    return int(raw * overhead_ratio)


def require_free_space(output_path: str | Path, required_bytes: int, safety_factor: float = 1.2) -> dict:
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(output)
    threshold = int(required_bytes * safety_factor)
    if usage.free < threshold:
        raise OSError(
            f"insufficient disk space: free={usage.free}, required={threshold}"
        )
    return {
        "free_bytes": usage.free,
        "estimated_bytes": required_bytes,
        "required_with_safety_bytes": threshold,
    }
