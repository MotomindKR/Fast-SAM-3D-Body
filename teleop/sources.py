from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np


def load_camera_intrinsics(path: str | Path) -> np.ndarray:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "camera_matrix" in data:
        matrix = np.asarray(data["camera_matrix"], dtype=np.float32)
    else:
        matrix = np.asarray(
            [
                [data["fx"], 0.0, data["cx"]],
                [0.0, data["fy"], data["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    if matrix.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 camera matrix, got {matrix.shape}")
    return matrix[None]


class OpenCVSource:
    """Camera, file, RTSP, or GStreamer source with a common read API."""

    def __init__(
        self,
        source: str | int,
        backend: str = "auto",
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        fourcc: str | None = None,
    ):
        if isinstance(source, str) and source.isdecimal():
            source = int(source)
        self.source = source
        api = cv2.CAP_GSTREAMER if backend == "gstreamer" else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(source, api)
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if fourcc is not None:
            if len(fourcc) != 4:
                raise ValueError("fourcc must contain exactly four characters")
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if width is not None:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            self.capture.set(cv2.CAP_PROP_FPS, fps)
        self._fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(self._fps) or self._fps <= 0:
            self._fps = 30.0
        self._is_file = isinstance(source, str) and Path(source).is_file()
        self._frame_index = 0
        self._start_timestamp_ns = time.time_ns()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return (
            int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def get_frame(self) -> tuple[np.ndarray | None, int | None]:
        ok, frame = self.capture.read()
        if not ok:
            return None, None
        if self._is_file:
            timestamp_ns = self._start_timestamp_ns + int(
                self._frame_index * 1e9 / self._fps
            )
        else:
            timestamp_ns = time.time_ns()
        self._frame_index += 1
        return frame, timestamp_ns

    def release(self) -> None:
        self.capture.release()
