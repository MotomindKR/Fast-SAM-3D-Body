from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time

from .protocol import SkeletonSnapshot, SkeletonStreamInfo
from .video import PreviewFrame


@dataclass(frozen=True, slots=True)
class ClientSnapshot:
    preview: PreviewFrame | None
    stream_info: SkeletonStreamInfo | None
    skeleton: SkeletonSnapshot | None
    grpc_state: str
    grpc_detail: str
    terminal_failure: BaseException | None
    preview_fps: float
    skeleton_fps: float
    preview_frames: int
    skeleton_frames: int
    preview_drops: int


class ClientState:
    """Thread-safe capacity-one state shared with the Qt main thread."""

    _RATE_WINDOW_NS = 2_000_000_000

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._preview: PreviewFrame | None = None
        self._stream_info: SkeletonStreamInfo | None = None
        self._skeleton: SkeletonSnapshot | None = None
        self._grpc_state = "disconnected"
        self._grpc_detail = "waiting for service"
        self._terminal_failure: BaseException | None = None
        self._preview_times: deque[int] = deque()
        self._skeleton_times: deque[int] = deque()
        self._preview_frames = 0
        self._skeleton_frames = 0
        self._preview_drops = 0

    def publish_preview(self, frame: PreviewFrame, *, dropped_buffers: int) -> None:
        now_ns = time.monotonic_ns()
        with self._lock:
            self._preview = frame
            self._preview_frames += 1
            self._preview_drops = dropped_buffers
            self._preview_times.append(now_ns)
            self._prune(self._preview_times, now_ns)

    def begin_stream(self, info: SkeletonStreamInfo) -> None:
        with self._lock:
            if (
                self._stream_info is None
                or self._stream_info.stream_instance_id != info.stream_instance_id
            ):
                self._skeleton = None
                self._skeleton_times.clear()
            self._stream_info = info

    def publish_skeleton(self, skeleton: SkeletonSnapshot) -> None:
        now_ns = skeleton.received_monotonic_ns
        with self._lock:
            if (
                self._stream_info is None
                or skeleton.stream_instance_id != self._stream_info.stream_instance_id
            ):
                return
            if (
                self._skeleton is not None
                and skeleton.frame_id <= self._skeleton.frame_id
            ):
                return
            self._skeleton = skeleton
            self._skeleton_frames += 1
            self._skeleton_times.append(now_ns)
            self._prune(self._skeleton_times, now_ns)

    def set_grpc_state(self, state: str, detail: str = "") -> None:
        with self._lock:
            self._grpc_state = state
            self._grpc_detail = detail

    def fail(self, error: BaseException) -> bool:
        with self._lock:
            if self._terminal_failure is not None:
                return False
            self._terminal_failure = error
            return True

    def snapshot(self) -> ClientSnapshot:
        now_ns = time.monotonic_ns()
        with self._lock:
            self._prune(self._preview_times, now_ns)
            self._prune(self._skeleton_times, now_ns)
            return ClientSnapshot(
                preview=self._preview,
                stream_info=self._stream_info,
                skeleton=self._skeleton,
                grpc_state=self._grpc_state,
                grpc_detail=self._grpc_detail,
                terminal_failure=self._terminal_failure,
                preview_fps=self._rate(self._preview_times),
                skeleton_fps=self._rate(self._skeleton_times),
                preview_frames=self._preview_frames,
                skeleton_frames=self._skeleton_frames,
                preview_drops=self._preview_drops,
            )

    @classmethod
    def _prune(cls, samples: deque[int], now_ns: int) -> None:
        cutoff = now_ns - cls._RATE_WINDOW_NS
        while samples and samples[0] < cutoff:
            samples.popleft()

    @staticmethod
    def _rate(samples: deque[int]) -> float:
        if len(samples) < 2:
            return 0.0
        duration_s = (samples[-1] - samples[0]) / 1e9
        return 0.0 if duration_s <= 0.0 else (len(samples) - 1) / duration_s
