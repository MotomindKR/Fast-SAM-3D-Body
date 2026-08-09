from __future__ import annotations

import logging
import threading

from .config import LoadedClientConfig, validate_declared_files
from .grpc_subscriber import SkeletonSubscriber
from .state import ClientState
from .video import CameraUdpPipeline
from .workers import capture_worker


def check_client_configuration(loaded: LoadedClientConfig) -> None:
    """Validate strict YAML, declared files, and both GStreamer sinks."""

    validate_declared_files(loaded.config)
    video = CameraUdpPipeline(loaded.config.gstreamer)
    video.stop()


def _stats_worker(
    *,
    state: ClientState,
    stop_requested: threading.Event,
    interval_s: float,
) -> None:
    while not stop_requested.wait(interval_s):
        snapshot = state.snapshot()
        logging.info(
            "camera=%.1f fps skeleton=%.1f fps preview_drops=%d "
            "grpc=%s tracking=%s frames=%d/%d",
            snapshot.preview_fps,
            snapshot.skeleton_fps,
            snapshot.preview_drops,
            snapshot.grpc_state,
            "unknown" if snapshot.tracking is None else snapshot.tracking.state,
            snapshot.preview_frames,
            snapshot.skeleton_frames,
        )


def run_client(loaded: LoadedClientConfig) -> None:
    """Run camera sender, gRPC subscriber, and Qt GUI until the window closes."""

    validate_declared_files(loaded.config)
    state = ClientState()
    stop_requested = threading.Event()
    video = CameraUdpPipeline(loaded.config.gstreamer)
    subscriber = SkeletonSubscriber(loaded.config.grpc, state, stop_requested)
    capture_thread: threading.Thread | None = None
    grpc_thread: threading.Thread | None = None
    stats_thread: threading.Thread | None = None
    reset_thread: threading.Thread | None = None

    def request_target_reset() -> None:
        nonlocal reset_thread
        if stop_requested.is_set() or not state.begin_target_reset():
            return

        def reset_worker() -> None:
            try:
                detail = subscriber.reset_target()
            except RuntimeError as error:
                detail = str(error)
                state.finish_target_reset(succeeded=False, detail=detail)
                logging.warning("Target reset failed: %s", detail)
            else:
                state.finish_target_reset(succeeded=True, detail=detail)
                logging.info("%s", detail)

        reset_thread = threading.Thread(
            target=reset_worker,
            name="fastsam-client-target-reset",
            daemon=True,
        )
        reset_thread.start()
    try:
        video.start()
        capture_thread = threading.Thread(
            target=capture_worker,
            kwargs={
                "video": video,
                "state": state,
                "stop_requested": stop_requested,
            },
            name="fastsam-client-camera",
            daemon=True,
        )
        grpc_thread = threading.Thread(
            target=subscriber.run,
            name="fastsam-client-grpc",
            daemon=True,
        )
        stats_thread = threading.Thread(
            target=_stats_worker,
            kwargs={
                "state": state,
                "stop_requested": stop_requested,
                "interval_s": loaded.config.runtime.stats_interval_s,
            },
            name="fastsam-client-stats",
            daemon=True,
        )
        capture_thread.start()
        grpc_thread.start()
        stats_thread.start()

        # Importing Qt/OpenGL only for an actual run keeps --check-config and
        # downstream non-GUI imports usable in headless processes.
        from .gui import run_gui

        run_gui(
            config=loaded.config.display,
            state=state,
            stop_requested=stop_requested,
            request_target_reset=request_target_reset,
        )
    finally:
        stop_requested.set()
        subscriber.stop()
        video.stop()
        timeout_s = loaded.config.runtime.shutdown_timeout_s
        for thread in (capture_thread, grpc_thread, stats_thread, reset_thread):
            if thread is not None:
                thread.join(timeout_s)
                if thread.is_alive():
                    logging.warning("Worker %s did not stop in time", thread.name)
    failure = state.snapshot().terminal_failure
    if failure is not None:
        raise RuntimeError("Camera/UDP pipeline terminated") from failure
