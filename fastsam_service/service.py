from __future__ import annotations

import asyncio
import logging
import signal
import threading
import time
from typing import Callable
import uuid

import numpy as np

from teleop import create_pipeline
from teleop.tracking import TargetSelection

from .broadcaster import LatestBroadcaster
from .config import LoadedServiceConfig, validate_declared_files
from .grpc_server import SkeletonGrpcServicer, create_grpc_server
from .gstreamer import GStreamerSource, MappedRGBFrame
from .proto import skeleton_pb2
from .protocol import (
    skeleton_frame_message,
    stream_info_message,
    tracking_state_message,
)
from .rectification import CameraRectifier
from .state import ServiceState


class ServiceWorkerError(RuntimeError):
    pass


def check_service_configuration(loaded: LoadedServiceConfig) -> CameraRectifier:
    """Validate schema artifacts, calibration maps, and GStreamer topology."""

    validate_declared_files(loaded.config)
    rectifier = CameraRectifier(loaded.config.camera)
    source = GStreamerSource(loaded.config.gstreamer, loaded.config.camera)
    source.stop()
    return rectifier


def _rectify_mapped(
    mapped: MappedRGBFrame,
    rectifier: CameraRectifier,
) -> tuple[np.ndarray, float]:
    with mapped:
        start_ns = time.perf_counter_ns()
        image = rectifier.rectify(mapped.image_rgb)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
    return image, elapsed_ms


def _pull_initial_frame(
    source: GStreamerSource,
    rectifier: CameraRectifier,
    timeout_s: float,
) -> tuple[np.ndarray, int, float]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        mapped = source.pull()
        if mapped is None:
            continue
        timestamp_ns = mapped.pts_ns
        image, elapsed_ms = _rectify_mapped(mapped, rectifier)
        return image, timestamp_ns, elapsed_ms
    raise TimeoutError("Timed out waiting for the first GStreamer RGB frame")


def _ingestion_worker(
    *,
    source: GStreamerSource,
    rectifier: CameraRectifier,
    pipeline,
    state: ServiceState,
    shutdown_requested: threading.Event,
    last_timestamp_ns: int,
    report_failure: Callable[[BaseException], None],
) -> None:
    try:
        while not shutdown_requested.is_set():
            mapped = source.pull()
            if mapped is None:
                continue
            timestamp_ns = mapped.pts_ns
            if mapped.discontinuity:
                mapped.close()
                raise RuntimeError("GStreamer timestamp discontinuity flag received")
            if timestamp_ns <= last_timestamp_ns:
                mapped.close()
                raise RuntimeError(
                    "GStreamer PTS must strictly increase: "
                    f"previous={last_timestamp_ns}, current={timestamp_ns}"
                )
            image, rectification_ms = _rectify_mapped(mapped, rectifier)
            state.record_rectification(rectification_ms)
            frame_id = pipeline.submit_frame(image, timestamp_ns)
            state.record_submission(frame_id, rectification_ms)
            last_timestamp_ns = timestamp_ns
    except BaseException as error:
        if not shutdown_requested.is_set():
            report_failure(error)
    finally:
        state.set_source_running(False)


def _output_worker(
    *,
    pipeline,
    state: ServiceState,
    broadcaster: LatestBroadcaster[skeleton_pb2.SkeletonFrame],
    event_broadcaster: LatestBroadcaster[skeleton_pb2.StreamEvent],
    loop: asyncio.AbstractEventLoop,
    shutdown_requested: threading.Event,
    report_failure: Callable[[BaseException], None],
) -> None:
    try:
        for frame in pipeline.iter_outputs():
            message = skeleton_frame_message(
                frame,
                rectification_ms=state.take_rectification(frame.frame_id),
            )
            loop.call_soon_threadsafe(
                _publish_if_current,
                state,
                broadcaster,
                event_broadcaster,
                message,
            )
        if not shutdown_requested.is_set():
            raise RuntimeError("Skeletal inference pipeline stopped unexpectedly")
    except BaseException as error:
        if not shutdown_requested.is_set():
            report_failure(error)


def _publish_if_current(
    state: ServiceState,
    broadcaster: LatestBroadcaster[skeleton_pb2.SkeletonFrame],
    event_broadcaster: LatestBroadcaster[skeleton_pb2.StreamEvent],
    message: skeleton_pb2.SkeletonFrame,
) -> None:
    if state.accept_output(message):
        broadcaster.publish_nowait(message)
        event_broadcaster.publish_nowait(skeleton_pb2.StreamEvent(skeleton=message))


def _publish_tracking(
    state: ServiceState,
    broadcaster: LatestBroadcaster[skeleton_pb2.SkeletonFrame],
    event_broadcaster: LatestBroadcaster[skeleton_pb2.StreamEvent],
    message: skeleton_pb2.TrackingStateEvent,
) -> None:
    state.record_tracking(message)
    if message.state not in ("ACQUIRED", "TRACKING", "REACQUIRED"):
        # Never serve a cached pose while the identity is unavailable.
        broadcaster.clear()
        event_broadcaster.clear()
    event_broadcaster.publish_nowait(skeleton_pb2.StreamEvent(tracking=message))


async def _log_status(
    *,
    stop_event: asyncio.Event,
    interval_s: float,
    status: Callable[[], skeleton_pb2.ServiceStatus],
) -> None:
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
        except TimeoutError:
            snapshot = status()
            logging.info(
                "source=%.1f fps skeleton=%.1f fps rectify_p95=%.2f ms "
                "pose_p95=%.2f ms conversion_p95=%.2f ms "
                "latency_p95=%.2f ms overwritten=%d "
                "grpc_drops=%d clients=%d",
                snapshot.source_fps,
                snapshot.skeleton_fps,
                snapshot.rectification_p95_ms,
                snapshot.pose_p95_ms,
                snapshot.conversion_p95_ms,
                snapshot.pipeline_latency_p95_ms,
                snapshot.pipeline_overwritten_frames,
                snapshot.grpc_delivery_drops,
                snapshot.grpc_subscribers,
            )


async def run_service(loaded: LoadedServiceConfig) -> None:
    """Run one fail-fast source/model/gRPC service until SIGINT or SIGTERM."""

    config = loaded.config
    validate_declared_files(config)
    # Both topology parsing and map construction happen before GPU allocation.
    rectifier = CameraRectifier(config.camera)
    source = GStreamerSource(config.gstreamer, config.camera)
    pipeline = None
    server = None
    broadcaster = LatestBroadcaster[skeleton_pb2.SkeletonFrame](config.grpc.max_clients)
    event_broadcaster = LatestBroadcaster[skeleton_pb2.StreamEvent](
        config.grpc.max_clients
    )
    ingestion_thread: threading.Thread | None = None
    output_thread: threading.Thread | None = None
    status_task: asyncio.Task[None] | None = None
    pipeline_started = False
    shutdown_requested = threading.Event()
    state = ServiceState(tracking_enabled=config.inference.person_selection == "track")
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    worker_errors: list[BaseException] = []
    installed_signals: list[signal.Signals] = []
    stream_instance_id = str(uuid.uuid4())

    def on_tracking_state(selection: TargetSelection, source_timestamp_ns: int) -> None:
        message = tracking_state_message(
            selection,
            stream_instance_id=stream_instance_id,
            source_timestamp_ns=source_timestamp_ns,
        )
        loop.call_soon_threadsafe(
            _publish_tracking,
            state,
            broadcaster,
            event_broadcaster,
            message,
        )

    def request_signal_shutdown() -> None:
        shutdown_requested.set()
        stop_event.set()

    def report_failure(error: BaseException) -> None:
        def record() -> None:
            if worker_errors:
                return
            worker_errors.append(error)
            state.record_failure(error)
            shutdown_requested.set()
            stop_event.set()

        loop.call_soon_threadsafe(record)

    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, request_signal_shutdown)
            installed_signals.append(signum)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        pipeline = create_pipeline(
            rectifier.camera_intrinsics,
            config=config.inference.to_teleop_config(),
            on_tracking_state=(
                on_tracking_state
                if config.inference.person_selection == "track"
                else None
            ),
        )
        source.start()
        state.set_source_running(True)
        warmup_image, warmup_timestamp_ns, _ = await asyncio.to_thread(
            _pull_initial_frame,
            source,
            rectifier,
            config.gstreamer.startup_timeout_s,
        )
        logging.info(
            "Warming %s profile (%d iteration%s)",
            config.inference.profile,
            config.runtime.warmup_iterations,
            "" if config.runtime.warmup_iterations == 1 else "s",
        )
        await asyncio.to_thread(
            pipeline.warmup,
            warmup_image,
            config.runtime.warmup_iterations,
        )
        # The source kept running while warmup populated model/TensorRT state.
        # Pull the newest frame instead of publishing the now-stale warmup input.
        first_image, first_timestamp_ns, first_rectification_ms = (
            await asyncio.to_thread(
                _pull_initial_frame,
                source,
                rectifier,
                config.gstreamer.startup_timeout_s,
            )
        )
        if first_timestamp_ns <= warmup_timestamp_ns:
            raise RuntimeError(
                "GStreamer PTS did not advance while the model warmed up"
            )

        stream_info = stream_info_message(
            loaded,
            rectifier,
            pipeline,
            instance_id=stream_instance_id,
        )

        def reset_target() -> int:
            pipeline.reset_target()
            output_cutoff_ns = time.perf_counter_ns()
            state.reset_tracking(output_cutoff_ns)
            broadcaster.clear()
            event_broadcaster.clear()
            event_broadcaster.publish_nowait(
                skeleton_pb2.StreamEvent(
                    tracking=skeleton_pb2.TrackingStateEvent(
                        stream_instance_id=stream_instance_id,
                        event_monotonic_ns=output_cutoff_ns,
                        state="UNLOCKED",
                        reason="explicit_reset",
                    )
                )
            )
            return output_cutoff_ns

        def service_status() -> skeleton_pb2.ServiceStatus:
            snapshot = state.status(pipeline, source)
            snapshot.grpc_delivery_drops = (
                broadcaster.delivery_drops + event_broadcaster.delivery_drops
            )
            snapshot.grpc_subscribers = (
                broadcaster.subscriber_count + event_broadcaster.subscriber_count
            )
            return snapshot

        servicer = SkeletonGrpcServicer(
            stream_info=stream_info,
            status=service_status,
            broadcaster=broadcaster,
            event_broadcaster=event_broadcaster,
            reset_target=reset_target,
            tracking_enabled=config.inference.person_selection == "track",
        )
        server = await create_grpc_server(config.grpc, servicer)

        pipeline.start()
        pipeline_started = True
        state.record_rectification(first_rectification_ms)
        first_frame_id = pipeline.submit_frame(first_image, first_timestamp_ns)
        state.record_submission(first_frame_id, first_rectification_ms)

        output_thread = threading.Thread(
            target=_output_worker,
            kwargs={
                "pipeline": pipeline,
                "state": state,
                "broadcaster": broadcaster,
                "event_broadcaster": event_broadcaster,
                "loop": loop,
                "shutdown_requested": shutdown_requested,
                "report_failure": report_failure,
            },
            name="fastsam-grpc-output",
            daemon=True,
        )
        ingestion_thread = threading.Thread(
            target=_ingestion_worker,
            kwargs={
                "source": source,
                "rectifier": rectifier,
                "pipeline": pipeline,
                "state": state,
                "shutdown_requested": shutdown_requested,
                "last_timestamp_ns": first_timestamp_ns,
                "report_failure": report_failure,
            },
            name="fastsam-gstreamer-input",
            daemon=True,
        )
        output_thread.start()
        ingestion_thread.start()
        await server.start()
        state.set_ready(True)
        status_task = asyncio.create_task(
            _log_status(
                stop_event=stop_event,
                interval_s=config.runtime.stats_interval_s,
                status=service_status,
            )
        )
        logging.info(
            "Skeletal stream ready on %s (instance %s)",
            config.grpc.listen,
            stream_info.stream_instance_id,
        )
        await stop_event.wait()
    finally:
        state.set_ready(False)
        shutdown_requested.set()
        source.stop()
        state.set_source_running(False)

        if ingestion_thread is not None:
            await asyncio.to_thread(
                ingestion_thread.join,
                config.gstreamer.pull_timeout_ms / 1000.0 + 2.0,
            )
            if ingestion_thread.is_alive():
                error = RuntimeError("GStreamer input worker did not stop")
                worker_errors.append(error)
                state.record_failure(error)

        if pipeline is not None:
            if pipeline_started:
                try:
                    pipeline.close_input()
                    await asyncio.to_thread(pipeline.wait)
                except BaseException as error:
                    if not worker_errors:
                        worker_errors.append(error)
                        state.record_failure(error)
                finally:
                    pipeline.stop()
            else:
                pipeline.stop()

        if output_thread is not None:
            await asyncio.to_thread(output_thread.join, 2.0)
            if output_thread.is_alive() and not worker_errors:
                error = RuntimeError("gRPC output worker did not stop")
                worker_errors.append(error)
                state.record_failure(error)

        broadcaster.close()
        event_broadcaster.close()
        if status_task is not None:
            status_task.cancel()
            await asyncio.gather(status_task, return_exceptions=True)
        if server is not None:
            await server.stop(config.runtime.shutdown_grace_s)
        for signum in installed_signals:
            loop.remove_signal_handler(signum)

    if worker_errors:
        first = worker_errors[0]
        raise ServiceWorkerError(str(first)) from first
