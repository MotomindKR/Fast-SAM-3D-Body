from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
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


@dataclass(slots=True)
class _DetectedFrame:
    video_frame: VideoFrame
    image_rgb: np.ndarray
    detection_result: dict
    detection_start_ns: int
    detection_end_ns: int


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


class _LatestFrameBatchSlot:
    """Keep only the newest complete temporal batch while inference is busy."""

    def __init__(self, batch_size: int):
        if batch_size <= 1:
            raise ValueError("batch_size must be greater than one")
        self.batch_size = batch_size
        self._condition = threading.Condition()
        self._frames = deque(maxlen=batch_size)
        self._closed = False

    def put(self, frame: VideoFrame) -> bool:
        with self._condition:
            overwritten = len(self._frames) == self.batch_size
            self._frames.append(frame)
            if len(self._frames) == self.batch_size:
                self._condition.notify()
            return overwritten

    def get(self, timeout_s: float = 0.1) -> list[VideoFrame] | None:
        with self._condition:
            self._condition.wait_for(
                lambda: len(self._frames) == self.batch_size or self._closed,
                timeout=timeout_s,
            )
            if len(self._frames) != self.batch_size:
                return None
            frames = list(self._frames)
            self._frames.clear()
            return frames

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
    """Bounded latest-frame capture/inference pipeline."""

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
        temporal_batch_size: int = 1,
        prefetch_detections: bool = False,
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
        if temporal_batch_size not in (1, 2, 3, 4):
            raise ValueError("temporal_batch_size must be 1, 2, 3, or 4")
        if temporal_batch_size > 1 and not strict_single_person:
            raise ValueError("Temporal batching requires strict single-person mode")
        if prefetch_detections and not strict_single_person:
            raise ValueError("Detection prefetch requires strict single-person mode")
        if temporal_batch_size > 1 and not hasattr(estimator, "process_image_batch"):
            raise TypeError("Estimator does not support temporal image batches")
        if prefetch_detections and not hasattr(estimator, "detect_one_image"):
            raise TypeError("Estimator does not support precomputed detections")
        self.temporal_batch_size = temporal_batch_size
        self.prefetch_detections = prefetch_detections

        self.metrics = PipelineMetrics()
        self._slot = (
            _LatestFrameSlot()
            if temporal_batch_size == 1
            else _LatestFrameBatchSlot(temporal_batch_size)
        )
        self._capture_slot = _LatestFrameSlot() if prefetch_detections else self._slot
        self._detection_stream = (
            torch.cuda.Stream()
            if prefetch_detections and torch.cuda.is_available()
            else None
        )
        self._running = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._detection_thread: threading.Thread | None = None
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
            if self.temporal_batch_size == 1:
                outputs = self.estimator.process_one_image(
                    image_rgb,
                    cam_int=self.camera_intrinsics,
                    bbox_thr=self.bbox_threshold,
                    hand_box_source=self.hand_box_source,
                    output_type="skeleton",
                    require_single_person=self.strict_single_person,
                )
            else:
                images = np.repeat(image_rgb[None], self.temporal_batch_size, axis=0)
                outputs = self.estimator.process_image_batch(
                    images,
                    cam_int=self.camera_intrinsics,
                    bbox_thr=self.bbox_threshold,
                    hand_box_source=self.hand_box_source,
                )
            if (
                self.temporal_batch_size == 1
                and not self.strict_single_person
                and outputs
            ):
                outputs = [
                    max(
                        outputs,
                        key=lambda output: float(output.get("person_confidence", 0.0)),
                    )
                ]
        return len(outputs) == self.temporal_batch_size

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
                if self._capture_slot.put(frame):
                    self.metrics.increment("overwritten")
                    self.metrics.increment("capture_overwritten")
        except BaseException as error:
            self._exception = error
        finally:
            self._capture_slot.close()

    def _detection_loop(self) -> None:
        try:
            while self._running.is_set() or not self._capture_slot.closed:
                video_frame = self._capture_slot.get(timeout_s=0.1)
                if video_frame is None:
                    if self._capture_slot.closed:
                        break
                    continue

                image_rgb = cv2.cvtColor(video_frame.image_bgr, cv2.COLOR_BGR2RGB)
                detection_start_ns = time.perf_counter_ns()
                if self._detection_stream is None:
                    detection_result = self.estimator.detect_one_image(
                        image_rgb, bbox_thr=self.bbox_threshold
                    )
                else:
                    with torch.cuda.stream(self._detection_stream):
                        detection_result = self.estimator.detect_one_image(
                            image_rgb, bbox_thr=self.bbox_threshold
                        )
                detection_end_ns = time.perf_counter_ns()
                detection_ms = (detection_end_ns - detection_start_ns) / 1e6
                self.metrics.record_detection(detection_ms)

                detection_count = len(detection_result.get("boxes", ()))
                if detection_count != 1:
                    self.metrics.increment(
                        "no_person" if detection_count == 0 else "multi_person"
                    )
                    continue
                detected_frame = _DetectedFrame(
                    video_frame=video_frame,
                    image_rgb=image_rgb,
                    detection_result=detection_result,
                    detection_start_ns=detection_start_ns,
                    detection_end_ns=detection_end_ns,
                )
                if self._slot.put(detected_frame):
                    self.metrics.increment("overwritten")
                    self.metrics.increment("pose_overwritten")
        except BaseException as error:
            self._exception = error
        finally:
            self._slot.close()

    def _inference_loop(self) -> None:
        try:
            while self._running.is_set() or not self._slot.closed:
                slot_output = self._slot.get(timeout_s=0.1)
                if slot_output is None:
                    if self._slot.closed:
                        break
                    continue

                slot_items = (
                    [slot_output] if self.temporal_batch_size == 1 else slot_output
                )
                if self.prefetch_detections:
                    video_frames = [item.video_frame for item in slot_items]
                    images_rgb = [item.image_rgb for item in slot_items]
                    detection_results = [item.detection_result for item in slot_items]
                else:
                    video_frames = slot_items
                    images_rgb = [
                        cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
                        for frame in video_frames
                    ]
                    detection_results = None
                inference_start_ns = time.perf_counter_ns()
                if self.prefetch_detections:
                    outputs = self.estimator.process_image_batch(
                        np.stack(images_rgb, axis=0),
                        detection_results=detection_results,
                        cam_int=self.camera_intrinsics,
                        bbox_thr=self.bbox_threshold,
                        hand_box_source=self.hand_box_source,
                    )
                elif self.temporal_batch_size == 1:
                    outputs = self.estimator.process_one_image(
                        images_rgb[0],
                        cam_int=self.camera_intrinsics,
                        bbox_thr=self.bbox_threshold,
                        hand_box_source=self.hand_box_source,
                        output_type="skeleton",
                        require_single_person=self.strict_single_person,
                    )
                else:
                    outputs = self.estimator.process_image_batch(
                        np.stack(images_rgb, axis=0),
                        cam_int=self.camera_intrinsics,
                        bbox_thr=self.bbox_threshold,
                        hand_box_source=self.hand_box_source,
                    )
                inference_end_ns = time.perf_counter_ns()
                inference_ms = (inference_end_ns - inference_start_ns) / 1e6
                if self.prefetch_detections:
                    pose_start_ns = inference_start_ns
                    pose_ms = inference_ms
                    detection_times_ms = [
                        (item.detection_end_ns - item.detection_start_ns) / 1e6
                        for item in slot_items
                    ]
                    queue_times_ms = [
                        (
                            max(
                                item.detection_start_ns
                                - item.video_frame.capture_monotonic_ns,
                                0,
                            )
                            + max(pose_start_ns - item.detection_end_ns, 0)
                        )
                        / 1e6
                        for item in slot_items
                    ]
                else:
                    measured_detection_ms = tuple(
                        float(value)
                        for value in getattr(
                            self.estimator, "last_frame_detection_ms", ()
                        )
                    )
                    if len(measured_detection_ms) != len(video_frames):
                        measured_detection_ms = (0.0,) * len(video_frames)
                    detection_times_ms = list(measured_detection_ms)
                    for detection_ms in detection_times_ms:
                        self.metrics.record_detection(detection_ms)
                    pose_ms = max(inference_ms - sum(detection_times_ms), 0.0)
                    pose_start_ns = inference_end_ns - int(pose_ms * 1e6)
                    detection_cursor_ns = inference_start_ns
                    queue_times_ms = []
                    for video_frame, detection_ms in zip(
                        video_frames, detection_times_ms
                    ):
                        detection_end_ns = detection_cursor_ns + int(detection_ms * 1e6)
                        queue_times_ms.append(
                            (
                                max(
                                    detection_cursor_ns
                                    - video_frame.capture_monotonic_ns,
                                    0,
                                )
                                + max(pose_start_ns - detection_end_ns, 0)
                            )
                            / 1e6
                        )
                        detection_cursor_ns = detection_end_ns

                if (
                    self.temporal_batch_size == 1
                    and not self.strict_single_person
                    and outputs
                ):
                    outputs = [
                        max(
                            outputs,
                            key=lambda output: float(
                                output.get("person_confidence", 0.0)
                            ),
                        )
                    ]

                if not outputs:
                    detection_counts = getattr(
                        self.estimator,
                        "last_frame_detection_counts",
                        (getattr(self.estimator, "last_detection_count", 0),),
                    )
                    for detection_count in detection_counts:
                        if detection_count == 0:
                            self.metrics.increment("no_person")
                        elif detection_count > 1:
                            self.metrics.increment("multi_person")
                    continue
                if len(outputs) != len(video_frames):
                    self.metrics.increment("multi_person")
                    raise RuntimeError(
                        f"Expected {len(video_frames)} skeletal outputs, got {len(outputs)}"
                    )
                for index, (video_frame, raw) in enumerate(zip(video_frames, outputs)):
                    publish_ns = time.perf_counter_ns()
                    skeleton = self.adapter.convert(
                        raw,
                        frame_id=video_frame.frame_id,
                        source_timestamp_ns=video_frame.source_timestamp_ns,
                        capture_monotonic_ns=video_frame.capture_monotonic_ns,
                        publish_monotonic_ns=publish_ns,
                        inference_ms=pose_ms,
                        detection_ms=detection_times_ms[index],
                        queue_ms=queue_times_ms[index],
                        pose_ms=pose_ms,
                    )
                    skeleton = self.filter.update(skeleton)
                    skeleton = replace(
                        skeleton, publish_monotonic_ns=time.perf_counter_ns()
                    )
                    published = self.publisher.publish(skeleton)
                    if not published:
                        self.metrics.increment("publisher_dropped")
                    self.metrics.record(
                        pose_ms=pose_ms,
                        queue_ms=queue_times_ms[index],
                        latency_ms=skeleton.latency_ms,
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
        if self.prefetch_detections:
            self._detection_thread = threading.Thread(
                target=self._detection_loop, name="skeleton-detection", daemon=True
            )
        self._inference_thread = threading.Thread(
            target=self._inference_loop, name="skeleton-inference", daemon=True
        )
        self._inference_thread.start()
        if self._detection_thread is not None:
            self._detection_thread.start()
        self._capture_thread.start()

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
            if self._detection_thread is not None:
                self._detection_thread.join()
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
        self._capture_slot.close()
        self._slot.close()
        try:
            self.source.release()
        finally:
            if self._capture_thread is not None:
                self._capture_thread.join(timeout=2.0)
            if self._detection_thread is not None:
                self._detection_thread.join(timeout=2.0)
            if self._inference_thread is not None:
                self._inference_thread.join(timeout=2.0)
            self.publisher.close()

    def close(self) -> None:
        self.stop()
