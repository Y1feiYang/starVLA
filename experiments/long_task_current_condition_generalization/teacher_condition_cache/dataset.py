"""Deterministic loading of the two training-time LIBERO camera views."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def _decode_video(path: Path, source_size: tuple[int, int]) -> np.ndarray:
    """Decode one complete view before opening the next AV1 decoder."""
    completed = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    width, height = source_size
    frame_bytes = width * height * 3
    if not completed.stdout or len(completed.stdout) % frame_bytes:
        raise ValueError(f"video has no decodable frames: {path}")
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        -1, height, width, 3
    )


class LiberoGoalFrameLoader:
    """Load sequential indexed frames with one VideoReader pair per episode."""

    def __init__(self, dataset_root: str | Path, image_size: tuple[int, int] = (224, 224)):
        self.dataset_root = Path(dataset_root).resolve()
        self.image_size = tuple(image_size)
        info = json.loads(
            (self.dataset_root / "meta/info.json").read_text(encoding="utf-8")
        )
        shape = info["features"]["observation.images.image"]["shape"]
        self.source_size = (int(shape[1]), int(shape[0]))
        self._episode_index: int | None = None
        self._frames: dict[str, np.ndarray] = {}

    def _open_episode(self, record: dict) -> None:
        episode_index = int(record["episode_index"])
        if self._episode_index == episode_index:
            return
        self._frames.clear()
        for view, relative_path in record["video_paths"].items():
            path = self.dataset_root / relative_path
            if not path.exists():
                raise FileNotFoundError(path)
            self._frames[view] = _decode_video(path, self.source_size)
        expected = int(record["episode_length"])
        lengths = {view: len(frames) for view, frames in self._frames.items()}
        if any(length < expected for length in lengths.values()):
            raise ValueError(
                f"video shorter than metadata for episode {episode_index}: {lengths}"
            )
        self._episode_index = episode_index

    def load(self, record: dict) -> dict:
        self._open_episode(record)
        frame_index = int(record["frame_index"])
        images = []
        for view in ("primary_image", "wrist_image"):
            frame = self._frames[view][frame_index]
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError(f"unexpected {view} frame shape/dtype: {frame.shape}/{frame.dtype}")
            # This intentionally matches LeRobotSingleDataset._pack_sample.
            images.append(Image.fromarray(frame).resize(self.image_size))
        return {"image": images, "lang": record["task"]}
