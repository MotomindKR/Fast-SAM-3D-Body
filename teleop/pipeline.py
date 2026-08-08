from __future__ import annotations

from dataclasses import replace
import threading
import time
from typing import Protocol

import cv2
import numpy as np
import torch

from .filtering import CausalSkeletonFilter
from .metrics import PipelineMetrics
from .publishers import SkeletonPublisher
from .skeleton import MHRSkeletonAdapter
from .types import SkeletonFrame, VideoFrame


class FrameSource(Protocol):
    @property
    def fps(self) -> float: ...

    def get_frame(self) -> tuple[np.ndarray | None, int | float | None]: ...

    def release(self) -> None: ...


class _LatestFrameSlot:
    def __init__(self):
        self._condition = threading.Condition()
        self._frame: VideoFrame | None = None
        self._closed = False

    def put(self, frame: VideoFrame) -> bool:
        with self._condition:
            overwritten = self._frame is not None
            self._frame = frame
            self._condition.notify()
            return overwritten

    def get(self, timeout_s: float = 0.1) -> VideoFrame | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._frame is not None or self._closed, timeout=timeout_s
            )
            frame = self._frame
            self._frame = None
            return frame

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed


def _timestamp_ns(value: int | float) -> int:
    if isinstance(value, float):
        return int(value * 1e9)
    value = int(value)
    # Existing repository sources return Unix timestamps in seconds as floats,
    # while the new sources return nanoseconds. Small integer values are seconds.
    return value * 1_000_000_000 if abs(value) < 10_000_000_000 else value


class SkeletonTeleopPipeline:
    """Latest-frame capture/inference pipeline with no temporal backlog."""

    def __init__(
        self,
        *,
        estimator,
        source: FrameSource,
        camera_intrinsics: np.ndarray | torch.Tensor,
        publisher: SkeletonPublisher,
        joint_set: str = "teleop",
        smoothing_time_constant_ms: float = 35.0,
        bbox_threshold: float = 0.5,
        hand_box_source: str = "yolo_pose",
        realtime_playback: bool = True,
        strict_single_person: bool = True,
    ):
        self.estimator = estimator
        self.source = source
        self.publisher = publisher
        self.camera_intrinsics = torch.as_tensor(camera_intrinsics, dtype=torch.float32)
        if self.camera_intrinsics.shape == (3, 3):
            self.camera_intrinsics = self.camera_intrinsics.unsqueeze(0)
        if self.camera_intrinsics.shape != (1, 3, 3):
            raise ValueError(
                f"camera_intrinsics must be (3,3) or (1,3,3), got {self.camera_intrinsics.shape}"
            )

        self.adapter = MHRSkeletonAdapter(
            estimator.mhr_joint_names, estimator.mhr_joint_parents, joint_set
        )
        self.filter = CausalSkeletonFilter(smoothing_time_constant_ms)
        self.bbox_threshold = bbox_threshold
        self.hand_box_source = hand_box_source
        self.realtime_playback = realtime_playback
        self.strict_single_person = strict_single_person

        self.metrics = PipelineMetrics()
        self._slot = _LatestFrameSlot()
        self._running = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None
        self._exception: BaseException | None = None
        self._output_condition = threading.Condition()
        self._latest_output: SkeletonFrame | None = None
        self._started = False
        self._closed = False

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    def warmup(self, image_bgr: np.ndarray, iterations: int = 2) -> bool:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        outputs = []
        for _ in range(max(iterations, 0)):
            outputs = self.estimator.process_one_image(
                image_rgb,
                cam_int=self.camera_intrinsics,
                bbox_thr=self.bbox_threshold,
                hand_box_source=self.hand_box_source,
                output_type="skeleton",
                require_single_person=self.strict_single_person,
            )
        return bool(outputs)

    def _capture_loop(self) -> None:
        frame_id = 0
        source_base_ns: int | None = None
        monotonic_base_ns: int | None = None
        try:
            while self._running.is_set():
                image, timestamp = self.source.get_frame()
                capture_ns = time.perf_counter_ns()
                if image is None or timestamp is None:
                    break
                source_ns = _timestamp_ns(timestamp)

                if self.realtime_playback:
                    if source_base_ns is None:
                        source_base_ns = source_ns
                        monotonic_base_ns = capture_ns
                    else:
                        target_ns = monotonic_base_ns + (source_ns - source_base_ns)
                        delay_s = (target_ns - time.perf_counter_ns()) / 1e9
                        if 0.0 < delay_s < 1.0:
                            time.sleep(delay_s)
                            capture_ns = time.perf_counter_ns()

                frame = VideoFrame(
                    image_bgr=image,
                    frame_id=frame_id,
                    source_timestamp_ns=source_ns,
                    capture_monotonic_ns=capture_ns,
                )
                frame_id += 1
                self.metrics.increment("captured")
                if self._slot.put(frame):
                    self.metrics.increment("overwritten")
        except BaseException as error:
            self._exception = error
        finally:
            self._slot.close()

    def _inference_loop(self) -> None:
        try:
            while self._running.is_set() or not self._slot.closed:
                video_frame = self._slot.get(timeout_s=0.1)
                if video_frame is None:
                    if self._slot.closed:
                        break
                    continue

                image_rgb = cv2.cvtColor(video_frame.image_bgr, cv2.COLOR_BGR2RGB)
                inference_start_ns = time.perf_counter_ns()
                outputs = self.estimator.process_one_image(
                    image_rgb,
                    cam_int=self.camera_intrinsics,
                    bbox_thr=self.bbox_threshold,
                    hand_box_source=self.hand_box_source,
                    output_type="skeleton",
                    require_single_person=self.strict_single_person,
                )
                inference_end_ns = time.perf_counter_ns()
                inference_ms = (inference_end_ns - inference_start_ns) / 1e6

                if not outputs:
                    detection_count = getattr(self.estimator, "last_detection_count", 0)
                    self.metrics.increment(
                        "multi_person" if detection_count > 1 else "no_person"
                    )
                    continue
                if self.strict_single_person and len(outputs) != 1:
                    self.metrics.increment("multi_person")
                    continue
                raw = max(
                    outputs,
                    key=lambda output: float(output.get("person_confidence", 0.0)),
                )
                publish_ns = time.perf_counter_ns()
                skeleton = self.adapter.convert(
                    raw,
                    frame_id=video_frame.frame_id,
                    source_timestamp_ns=video_frame.source_timestamp_ns,
                    capture_monotonic_ns=video_frame.capture_monotonic_ns,
                    publish_monotonic_ns=publish_ns,
                    inference_ms=inference_ms,
                )
                skeleton = self.filter.update(skeleton)
                skeleton = replace(
                    skeleton, publish_monotonic_ns=time.perf_counter_ns()
                )
                published = self.publisher.publish(skeleton)
                if not published:
                    self.metrics.increment("publisher_dropped")
                self.metrics.record(
                    skeleton.inference_ms,
                    skeleton.latency_ms,
                    published=published,
                )
                with self._output_condition:
                    self._latest_output = skeleton
                    self._output_condition.notify_all()
        except BaseException as error:
            self._exception = error
        finally:
            self._running.clear()

    def start(self) -> None:
        if self._running.is_set():
            raise RuntimeError("Pipeline is already running")
        if self._started:
            raise RuntimeError("Pipeline instances cannot be restarted")
        self._started = True
        self.metrics.reset()
        self._running.set()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="skeleton-capture", daemon=True
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop, name="skeleton-inference", daemon=True
        )
        self._capture_thread.start()
        self._inference_thread.start()

    def wait_for_output(
        self, after_frame_id: int = -1, timeout_s: float | None = None
    ) -> SkeletonFrame | None:
        with self._output_condition:
            self._output_condition.wait_for(
                lambda: (
                    self._latest_output is not None
                    and self._latest_output.frame_id > after_frame_id
                )
                or not self._running.is_set(),
                timeout=timeout_s,
            )
            output = self._latest_output
            if output is not None and output.frame_id > after_frame_id:
                return output
            return None

    def run(self) -> None:
        self.start()
        assert self._capture_thread is not None
        assert self._inference_thread is not None
        try:
            self._capture_thread.join()
            self._inference_thread.join()
        finally:
            self.stop()
        self.raise_if_failed()

    def raise_if_failed(self) -> None:
        if self._exception is not None:
            raise self._exception

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._running.clear()
        self._slot.close()
        try:
            self.source.release()
        finally:
            if self._capture_thread is not None:
                self._capture_thread.join(timeout=2.0)
            if self._inference_thread is not None:
                self._inference_thread.join(timeout=2.0)
            self.publisher.close()

    def close(self) -> None:
        self.stop()
