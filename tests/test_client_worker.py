from __future__ import annotations

from collections import deque
import threading

import numpy as np

from fastsam_client.state import ClientState
from fastsam_client.video import PreviewFrame
from fastsam_client.workers import capture_worker


def _preview(pts_ns: int, *, discontinuity: bool = False) -> PreviewFrame:
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    image.setflags(write=False)
    return PreviewFrame(
        image_rgb=image,
        pts_ns=pts_ns,
        discontinuity=discontinuity,
    )


class _FakeVideo:
    def __init__(
        self,
        frames: list[PreviewFrame],
        stop_requested: threading.Event,
        *,
        dropped_buffers: int = 0,
    ) -> None:
        self._frames = deque(frames)
        self._stop_requested = stop_requested
        self._dropped_buffers = dropped_buffers

    def pull(self) -> PreviewFrame | None:
        if self._frames:
            return self._frames.popleft()
        self._stop_requested.set()
        return None

    @property
    def dropped_buffers(self) -> int:
        return self._dropped_buffers


def test_capture_worker_accepts_forward_discontinuity_after_drop() -> None:
    stop_requested = threading.Event()
    state = ClientState()
    video = _FakeVideo(
        [_preview(100), _preview(200, discontinuity=True)],
        stop_requested,
        dropped_buffers=1,
    )

    capture_worker(
        video=video,  # type: ignore[arg-type]
        state=state,
        stop_requested=stop_requested,
    )

    snapshot = state.snapshot()
    assert snapshot.terminal_failure is None
    assert snapshot.preview_frames == 2
    assert snapshot.preview is not None
    assert snapshot.preview.pts_ns == 200
    assert snapshot.preview_drops == 1


def test_capture_worker_accepts_backward_pts_without_discontinuity() -> None:
    stop_requested = threading.Event()
    state = ClientState()
    video = _FakeVideo(
        [_preview(50_476_333), _preview(29_759_084)],
        stop_requested,
    )

    capture_worker(
        video=video,  # type: ignore[arg-type]
        state=state,
        stop_requested=stop_requested,
    )

    snapshot = state.snapshot()
    assert snapshot.terminal_failure is None
    assert snapshot.preview_frames == 2
    assert snapshot.preview is not None
    assert snapshot.preview.pts_ns == 29_759_084


def test_capture_worker_accepts_repeated_pts() -> None:
    stop_requested = threading.Event()
    state = ClientState()
    video = _FakeVideo([_preview(100), _preview(100)], stop_requested)

    capture_worker(
        video=video,  # type: ignore[arg-type]
        state=state,
        stop_requested=stop_requested,
    )

    snapshot = state.snapshot()
    assert snapshot.terminal_failure is None
    assert snapshot.preview_frames == 2
