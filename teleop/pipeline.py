from __future__ import annotations

from collections.abc import Callable, Iterator
from collections import deque
from dataclasses import dataclass, replace
import threading
import time
from typing import Protocol

import cv2
import numpy as np
import torch

from .filtering import CausalSkeletonFilter
from .gpu_coordination import CUDA_GRAPH_CAPTURE_LOCK
from .metrics import PipelineMetrics
from .skeleton import MHRSkeletonAdapter
from .tracking import PersonTargetTracker, TargetSelection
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
    detection_result: dict[str, object]
    detection_start_ns: int
    detection_end_ns: int
    target_selection: TargetSelection | None = None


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
    """Transport-free, bounded latest-frame capture and skeleton inference."""

    def __init__(
        self,
        *,
        estimator,
        source: FrameSource,
        camera_intrinsics: np.ndarray | torch.Tensor,
        on_skeleton: Callable[[SkeletonFrame], None] | None = None,
        joint_set: str = "teleop",
        smoothing_time_constant_ms: float = 35.0,
        bbox_threshold: float = 0.5,
        hand_box_source: str = "yolo_pose",
        realtime_playback: bool = True,
        strict_single_person: bool = True,
        temporal_batch_size: int = 1,
        prefetch_detections: bool = False,
        person_selection: str = "strict",
        target_init_strategy: str = "center",
        target_max_gap_ms: float = 750.0,
        target_max_association_cost: float = 0.65,
        target_min_association_margin: float = 0.08,
    ):
        self.estimator = estimator
        self.source = source
        if on_skeleton is not None and not callable(on_skeleton):
            raise TypeError("on_skeleton must be callable")
        self.on_skeleton = on_skeleton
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
        if person_selection not in ("strict", "track"):
            raise ValueError("person_selection must be strict or track")
        if person_selection == "track" and not strict_single_person:
            raise ValueError("Target tracking requires strict single-person pose mode")
        if temporal_batch_size > 1 and not hasattr(estimator, "process_image_batch"):
            raise TypeError("Estimator does not support temporal image batches")
        if prefetch_detections and not hasattr(estimator, "detect_one_image"):
            raise TypeError("Estimator does not support precomputed detections")
        if person_selection == "track" and not hasattr(estimator, "detect_one_image"):
            raise TypeError("Estimator does not support target-tracking detections")
        if person_selection == "track" and not hasattr(
            estimator, "process_image_batch"
        ):
            raise TypeError("Estimator does not support preselected detections")
        self.temporal_batch_size = temporal_batch_size
        self.prefetch_detections = prefetch_detections
        self.person_selection = person_selection
        self.target_tracker = (
            PersonTargetTracker(
                initial_strategy=target_init_strategy,
                max_gap_ms=target_max_gap_ms,
                max_association_cost=target_max_association_cost,
                min_association_margin=target_min_association_margin,
            )
            if person_selection == "track"
            else None
        )
        self._target_control_lock = threading.RLock()
        self._last_filter_track_id: int | None = None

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

    def _select_detection(
        self,
        detection_result: dict[str, object],
        image_rgb: np.ndarray,
        timestamp_ns: int,
        *,
        record_metrics: bool = True,
    ) -> tuple[dict[str, object] | None, TargetSelection | None]:
        detection_count = len(detection_result.get("boxes", ()))
        if record_metrics:
            if detection_count == 0:
                self.metrics.increment("no_person")
            elif detection_count > 1:
                # In target-tracking mode this is an observation, not a
                # rejection: exactly one selected detection still reaches pose.
                self.metrics.increment("multi_person")

        if self.target_tracker is None:
            return (detection_result, None) if detection_count == 1 else (None, None)

        with self._target_control_lock:
            selection = self.target_tracker.update(
                detection_result, image_rgb, timestamp_ns
            )
        if record_metrics:
            if selection.state == "ACQUIRED":
                self.metrics.increment("target_acquired")
            elif selection.state == "REACQUIRED":
                self.metrics.increment("target_reacquired")
            elif selection.state == "OCCLUDED":
                self.metrics.increment("target_occluded")
            elif selection.state == "AMBIGUOUS":
                self.metrics.increment("target_ambiguous")
            if selection.reason == "lost_timeout":
                self.metrics.increment("target_lost")
        return selection.detection_result, selection

    def reset_target(self) -> None:
        """Explicitly release a target lock and permit a new acquisition."""

        if self.target_tracker is None:
            raise RuntimeError("Target tracking is not enabled")
        with self._target_control_lock:
            self.target_tracker.reset()
            self.filter.reset()
            self._last_filter_track_id = None

    def warmup(self, image_bgr: np.ndarray, iterations: int = 2) -> bool:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        outputs = []
        for _ in range(max(iterations, 0)):
            if self.target_tracker is not None:
                detection_result = self.estimator.detect_one_image(
                    image_rgb, bbox_thr=self.bbox_threshold
                )
                selected_detection, _ = self._select_detection(
                    detection_result,
                    image_rgb,
                    time.perf_counter_ns(),
                    record_metrics=False,
                )
                if selected_detection is None:
                    outputs = []
                    continue
                images = np.repeat(image_rgb[None], self.temporal_batch_size, axis=0)
                outputs = self.estimator.process_image_batch(
                    images,
                    detection_results=[
                        selected_detection for _ in range(self.temporal_batch_size)
                    ],
                    cam_int=self.camera_intrinsics,
                    bbox_thr=self.bbox_threshold,
                    hand_box_source=self.hand_box_source,
                )
            elif self.temporal_batch_size == 1:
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
                with CUDA_GRAPH_CAPTURE_LOCK:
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

                selected_detection, target_selection = self._select_detection(
                    detection_result,
                    image_rgb,
                    video_frame.capture_monotonic_ns,
                )
                if selected_detection is None:
                    continue
                detected_frame = _DetectedFrame(
                    video_frame=video_frame,
                    image_rgb=image_rgb,
                    detection_result=selected_detection,
                    detection_start_ns=detection_start_ns,
                    detection_end_ns=detection_end_ns,
                    target_selection=target_selection,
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
                external_detection = (
                    self.prefetch_detections or self.target_tracker is not None
                )
                detected_items: list[_DetectedFrame] = []
                if self.prefetch_detections:
                    detected_items = slot_items
                    video_frames = [item.video_frame for item in detected_items]
                    images_rgb = [item.image_rgb for item in detected_items]
                elif self.target_tracker is not None:
                    video_frames = slot_items
                    images_rgb = [
                        cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
                        for frame in video_frames
                    ]
                    selection_failed = False
                    for video_frame, image_rgb in zip(video_frames, images_rgb):
                        detection_start_ns = time.perf_counter_ns()
                        detection_result = self.estimator.detect_one_image(
                            image_rgb, bbox_thr=self.bbox_threshold
                        )
                        detection_end_ns = time.perf_counter_ns()
                        self.metrics.record_detection(
                            (detection_end_ns - detection_start_ns) / 1e6
                        )
                        selected_detection, target_selection = self._select_detection(
                            detection_result,
                            image_rgb,
                            video_frame.capture_monotonic_ns,
                        )
                        if selected_detection is None:
                            selection_failed = True
                            break
                        detected_items.append(
                            _DetectedFrame(
                                video_frame=video_frame,
                                image_rgb=image_rgb,
                                detection_result=selected_detection,
                                detection_start_ns=detection_start_ns,
                                detection_end_ns=detection_end_ns,
                                target_selection=target_selection,
                            )
                        )
                    if selection_failed:
                        continue
                else:
                    video_frames = slot_items
                    images_rgb = [
                        cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
                        for frame in video_frames
                    ]
                detection_results = (
                    [item.detection_result for item in detected_items]
                    if external_detection
                    else None
                )
                target_selections = (
                    [item.target_selection for item in detected_items]
                    if external_detection
                    else [None for _ in video_frames]
                )
                inference_start_ns = time.perf_counter_ns()
                if external_detection:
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
                if external_detection:
                    pose_start_ns = inference_start_ns
                    pose_ms = inference_ms
                    detection_times_ms = [
                        (item.detection_end_ns - item.detection_start_ns) / 1e6
                        for item in detected_items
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
                        for item in detected_items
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
                    if not external_detection:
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
                for index, (video_frame, raw, target_selection) in enumerate(
                    zip(video_frames, outputs, target_selections)
                ):
                    output_ns = time.perf_counter_ns()
                    skeleton = self.adapter.convert(
                        raw,
                        frame_id=video_frame.frame_id,
                        source_timestamp_ns=video_frame.source_timestamp_ns,
                        capture_monotonic_ns=video_frame.capture_monotonic_ns,
                        output_monotonic_ns=output_ns,
                        inference_ms=pose_ms,
                        detection_ms=detection_times_ms[index],
                        queue_ms=queue_times_ms[index],
                        pose_ms=pose_ms,
                    )
                    with self._target_control_lock:
                        if target_selection is not None:
                            assert self.target_tracker is not None
                            # A reset may happen while pose inference is in
                            # flight. Never emit that stale target afterward.
                            if (
                                self.target_tracker.active_track_id
                                != target_selection.track_id
                                or self.target_tracker.state
                                not in ("ACQUIRED", "TRACKING", "REACQUIRED")
                            ):
                                continue
                            skeleton = replace(
                                skeleton,
                                tracking_state=target_selection.state,
                                track_id=target_selection.track_id,
                                association_confidence=(
                                    target_selection.association_confidence
                                ),
                                target_age_frames=(target_selection.target_age_frames),
                            )
                            if self._last_filter_track_id != target_selection.track_id:
                                self.filter.reset()
                                self._last_filter_track_id = target_selection.track_id
                        skeleton = self.filter.update(skeleton)
                        skeleton = replace(
                            skeleton, output_monotonic_ns=time.perf_counter_ns()
                        )
                    self.metrics.record(
                        pose_ms=pose_ms,
                        queue_ms=queue_times_ms[index],
                        latency_ms=skeleton.latency_ms,
                    )
                    with self._output_condition:
                        self._latest_output = skeleton
                        self._output_condition.notify_all()
                    if self.on_skeleton is not None:
                        self.on_skeleton(skeleton)
        except BaseException as error:
            self._exception = error
        finally:
            self._running.clear()
            with self._output_condition:
                self._output_condition.notify_all()

    def start(self) -> None:
        if self._running.is_set():
            raise RuntimeError("Pipeline is already running")
        if self._started:
            raise RuntimeError("Pipeline instances cannot be restarted")
        self._started = True
        self.metrics.reset()
        if (
            self.target_tracker is not None
            and self.target_tracker.active_track_id is not None
        ):
            # Warmup commonly acquires the initial target before the metrics
            # window begins; expose that active acquisition in the run report.
            self.metrics.increment("target_acquired")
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

    def iter_outputs(self, timeout_s: float = 0.1) -> Iterator[SkeletonFrame]:
        """Yield the newest skeletons until the running pipeline finishes.

        A slow consumer skips intermediate frames instead of creating a queue.
        Call start() before iterating.
        """

        if not self._started:
            raise RuntimeError("Call start() before iter_outputs()")

        after_frame_id = -1
        while True:
            output = self.wait_for_output(after_frame_id, timeout_s)
            if output is not None:
                after_frame_id = output.frame_id
                yield output
                continue
            if not self._running.is_set():
                self.raise_if_failed()
                break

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
        with self._output_condition:
            self._output_condition.notify_all()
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

    def close(self) -> None:
        self.stop()
