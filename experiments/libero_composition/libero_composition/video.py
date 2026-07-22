from __future__ import annotations

from pathlib import Path

import av
import numpy as np


class _Writer:
    def __init__(self, path: Path, fps: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), mode="w")
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.width = 256
        self.stream.height = 256
        self.stream.pix_fmt = "yuv420p"

    def write(self, image: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(np.asarray(image, dtype=np.uint8), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


class DualViewRecorder:
    def __init__(self, agent_path: Path, wrist_path: Path, *, fps: int, stride: int):
        self.stride = stride
        self._step = 0
        self._agent = _Writer(agent_path, fps)
        self._wrist = _Writer(wrist_path, fps)

    def write(self, observation: dict[str, np.ndarray]) -> None:
        if self._step % self.stride == 0:
            self._agent.write(observation["video.image"])
            self._wrist.write(observation["video.wrist_image"])
        self._step += 1

    def close(self) -> None:
        self._agent.close()
        self._wrist.close()

    def __enter__(self) -> "DualViewRecorder":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
