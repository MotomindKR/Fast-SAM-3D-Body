from __future__ import annotations

from collections import deque
import threading
import time

import numpy as np


class PipelineMetrics:
    def __init__(self, history_size: int = 4096):
        self._lock = threading.Lock()
        self.history_size = history_size
        self.reset()

    def reset(self) -> None:
        """Start a fresh measurement window after model warmup."""

        with self._lock:
            self.started_monotonic_ns = time.perf_counter_ns()
            self.captured = 0
            self.overwritten = 0
            self.capture_overwritten = 0
            self.pose_overwritten = 0
            self.inferred = 0
            self.published = 0
            self.no_person = 0
            self.multi_person = 0
            self.target_acquired = 0
            self.target_reacquired = 0
            self.target_occluded = 0
            self.target_ambiguous = 0
            self.target_lost = 0
            self.publisher_dropped = 0
            self.detection_ms = deque(maxlen=self.history_size)
            self.queue_ms = deque(maxlen=self.history_size)
            self.pose_ms = deque(maxlen=self.history_size)
            self.latency_ms = deque(maxlen=self.history_size)

    def increment(self, field: str, amount: int = 1) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + amount)

    def record(
        self,
        pose_ms: float,
        queue_ms: float,
        latency_ms: float,
        *,
        published: bool = True,
    ) -> None:
        with self._lock:
            self.inferred += 1
            if published:
                self.published += 1
            self.queue_ms.append(float(queue_ms))
            self.pose_ms.append(float(pose_ms))
            self.latency_ms.append(float(latency_ms))

    def record_detection(self, detection_ms: float) -> None:
        with self._lock:
            self.detection_ms.append(float(detection_ms))

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            elapsed_s = max(
                (time.perf_counter_ns() - self.started_monotonic_ns) / 1e9, 1e-9
            )
            detection = np.asarray(self.detection_ms, dtype=np.float64)
            queue = np.asarray(self.queue_ms, dtype=np.float64)
            pose = np.asarray(self.pose_ms, dtype=np.float64)
            latency = np.asarray(self.latency_ms, dtype=np.float64)

            def percentile(values: np.ndarray, value: float) -> float:
                return (
                    float(np.percentile(values, value)) if len(values) else float("nan")
                )

            return {
                "elapsed_s": elapsed_s,
                "captured": self.captured,
                "overwritten": self.overwritten,
                "capture_overwritten": self.capture_overwritten,
                "pose_overwritten": self.pose_overwritten,
                "inferred": self.inferred,
                "published": self.published,
                "no_person": self.no_person,
                "multi_person": self.multi_person,
                "target_acquired": self.target_acquired,
                "target_reacquired": self.target_reacquired,
                "target_occluded": self.target_occluded,
                "target_ambiguous": self.target_ambiguous,
                "target_lost": self.target_lost,
                "publisher_dropped": self.publisher_dropped,
                "capture_fps": self.captured / elapsed_s,
                "publish_fps": self.published / elapsed_s,
                "detection_p50_ms": percentile(detection, 50),
                "detection_p95_ms": percentile(detection, 95),
                "queue_p50_ms": percentile(queue, 50),
                "queue_p95_ms": percentile(queue, 95),
                "pose_p50_ms": percentile(pose, 50),
                "pose_p95_ms": percentile(pose, 95),
                # Compatibility aliases retained for existing dashboards.
                "inference_p50_ms": percentile(pose, 50),
                "inference_p95_ms": percentile(pose, 95),
                "latency_p50_ms": percentile(latency, 50),
                "latency_p95_ms": percentile(latency, 95),
                "latency_p99_ms": percentile(latency, 99),
            }
