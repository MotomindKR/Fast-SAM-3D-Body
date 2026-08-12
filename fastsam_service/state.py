from __future__ import annotations

from collections import OrderedDict, deque
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from .proto import skeleton_pb2
from .protocol import finite_or_zero
from .secrets import redact_secrets

if TYPE_CHECKING:
    from teleop import SkeletonTeleopPipeline

    from .gstreamer import GStreamerSource


class ServiceState:
    """Small thread-safe state/metrics bridge used by workers and gRPC."""

    def __init__(self, *, tracking_enabled: bool, history_size: int = 4096):
        self._lock = threading.Lock()
        self._started_ns: int | None = None
        self._tracking_enabled = tracking_enabled
        self._ready = False
        self._source_running = False
        self._source_frames = 0
        self._rectification_ms: deque[float] = deque(maxlen=history_size)
        self._frame_rectification: OrderedDict[int, float] = OrderedDict()
        self._history_size = history_size
        self._latest_frame_id = 0
        self._latest_timestamp_ns = 0
        self._tracking_state = "IDLE"
        self._tracking_reason = "waiting_for_target"
        self._active_track_id: int | None = None
        self._minimum_output_monotonic_ns = 0
        self._minimum_source_timestamp_ns = -1
        self._terminal_failure = ""

    def set_ready(self, value: bool) -> None:
        with self._lock:
            self._ready = value

    def set_source_running(self, value: bool) -> None:
        with self._lock:
            self._source_running = value

    def record_rectification(self, elapsed_ms: float) -> None:
        with self._lock:
            if self._started_ns is None:
                self._started_ns = time.perf_counter_ns()
            self._source_frames += 1
            self._rectification_ms.append(float(elapsed_ms))

    def record_submission(self, frame_id: int, rectification_ms: float) -> None:
        with self._lock:
            self._frame_rectification[frame_id] = float(rectification_ms)
            self._frame_rectification.move_to_end(frame_id)
            while len(self._frame_rectification) > self._history_size:
                self._frame_rectification.popitem(last=False)

    def take_rectification(self, frame_id: int) -> float:
        with self._lock:
            return self._frame_rectification.pop(frame_id, 0.0)

    def accept_output(self, frame: skeleton_pb2.SkeletonFrame) -> bool:
        with self._lock:
            if frame.output_monotonic_ns <= self._minimum_output_monotonic_ns:
                return False
            if frame.source_timestamp_ns <= self._minimum_source_timestamp_ns:
                return False
            self._latest_frame_id = frame.frame_id
            self._latest_timestamp_ns = frame.source_timestamp_ns
            self._tracking_state = frame.tracking_state
            if (
                not self._tracking_reason
                or self._tracking_reason == "waiting_for_target"
            ):
                self._tracking_reason = "pose_output"
            self._active_track_id = (
                int(frame.track_id) if frame.HasField("track_id") else None
            )
            return True

    def record_tracking(self, event: skeleton_pb2.TrackingStateEvent) -> None:
        with self._lock:
            self._tracking_state = event.state
            self._tracking_reason = event.reason
            self._active_track_id = (
                int(event.track_id) if event.HasField("track_id") else None
            )
            if event.state not in ("ACQUIRED", "TRACKING", "REACQUIRED"):
                self._minimum_source_timestamp_ns = max(
                    self._minimum_source_timestamp_ns,
                    int(event.source_timestamp_ns),
                )

    def reset_tracking(self, output_cutoff_ns: int) -> None:
        with self._lock:
            self._minimum_output_monotonic_ns = max(
                self._minimum_output_monotonic_ns, output_cutoff_ns
            )
            self._tracking_state = "UNLOCKED"
            self._tracking_reason = "explicit_reset"
            self._active_track_id = None

    def record_failure(self, error: BaseException) -> None:
        with self._lock:
            if not self._terminal_failure:
                self._terminal_failure = redact_secrets(
                    f"{type(error).__name__}: {error}"
                )

    def status(
        self,
        pipeline: "SkeletonTeleopPipeline",
        source: "GStreamerSource",
    ) -> skeleton_pb2.ServiceStatus:
        pipeline_metrics = pipeline.metrics.snapshot()
        try:
            gstreamer_drops = source.dropped_buffers
        except Exception:
            gstreamer_drops = 0
        with self._lock:
            started_ns = self._started_ns or time.perf_counter_ns()
            elapsed_s = max((time.perf_counter_ns() - started_ns) / 1e9, 1e-9)
            rectification = np.asarray(self._rectification_ms, dtype=np.float64)
            rectification_p50 = (
                float(np.percentile(rectification, 50)) if len(rectification) else 0.0
            )
            rectification_p95 = (
                float(np.percentile(rectification, 95)) if len(rectification) else 0.0
            )
            status = skeleton_pb2.ServiceStatus(
                ready=self._ready,
                source_running=self._source_running,
                inference_running=pipeline.is_running,
                tracking_enabled=self._tracking_enabled,
                tracking_state=self._tracking_state,
                latest_frame_id=self._latest_frame_id,
                latest_source_timestamp_ns=self._latest_timestamp_ns,
                source_frames=self._source_frames,
                submitted_frames=int(pipeline_metrics["submitted"]),
                gstreamer_dropped_buffers=gstreamer_drops,
                pipeline_overwritten_frames=int(pipeline_metrics["overwritten"]),
                inferred_frames=int(pipeline_metrics["inferred"]),
                no_person_frames=int(pipeline_metrics["no_person"]),
                multi_person_frames=int(pipeline_metrics["multi_person"]),
                source_fps=self._source_frames / elapsed_s,
                skeleton_fps=finite_or_zero(pipeline_metrics["skeleton_fps"]),
                rectification_p50_ms=rectification_p50,
                rectification_p95_ms=rectification_p95,
                detection_p95_ms=finite_or_zero(pipeline_metrics["detection_p95_ms"]),
                queue_p95_ms=finite_or_zero(pipeline_metrics["queue_p95_ms"]),
                pose_p95_ms=finite_or_zero(pipeline_metrics["pose_p95_ms"]),
                conversion_p95_ms=finite_or_zero(pipeline_metrics["conversion_p95_ms"]),
                pipeline_latency_p95_ms=finite_or_zero(
                    pipeline_metrics["latency_p95_ms"]
                ),
                terminal_failure=self._terminal_failure,
                tracking_reason=self._tracking_reason,
            )
            if self._active_track_id is not None:
                status.active_track_id = self._active_track_id
            return status
