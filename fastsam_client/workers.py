from __future__ import annotations

import logging
import threading

from .state import ClientState
from .video import CameraUdpPipeline


def capture_worker(
    *,
    video: CameraUdpPipeline,
    state: ClientState,
    stop_requested: threading.Event,
) -> None:
    last_pts_ns: int | None = None
    try:
        while not stop_requested.is_set():
            frame = video.pull()
            if frame is None:
                continue
            if last_pts_ns is not None:
                if frame.discontinuity:
                    raise RuntimeError(
                        "Camera preview timestamp discontinuity received"
                    )
                if frame.pts_ns <= last_pts_ns:
                    raise RuntimeError(
                        "Camera preview PTS must strictly increase: "
                        f"previous={last_pts_ns}, current={frame.pts_ns}"
                    )
            last_pts_ns = frame.pts_ns
            state.publish_preview(frame, dropped_buffers=video.dropped_buffers)
    except BaseException as error:
        if not stop_requested.is_set() and state.fail(error):
            logging.error("Camera/UDP worker failed: %s", error)
            stop_requested.set()
