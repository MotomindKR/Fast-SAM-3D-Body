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
    try:
        while not stop_requested.is_set():
            frame = video.pull()
            if frame is None:
                continue
            # The preview is arrival-ordered and latest-only. AVFoundation may
            # reset or reorder PTS without setting DISCONT, so source PTS is
            # retained as metadata but is not a valid client shutdown guard.
            state.publish_preview(frame, dropped_buffers=video.dropped_buffers)
    except BaseException as error:
        if not stop_requested.is_set() and state.fail(error):
            logging.error("Camera/UDP worker failed: %s", error)
            stop_requested.set()
