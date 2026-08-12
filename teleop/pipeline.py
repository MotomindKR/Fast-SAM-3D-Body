from __future__ import annotations

from collections.abc import Callable, Iterator
from collections import deque
from dataclasses import dataclass, replace
from numbers import Integral
import threading
import time
from typing import Generic, TypeVar

import numpy as np
import torch

from .filtering import CausalSkeletonFilter
from .gpu_coordination import CUDA_GRAPH_CAPTURE_LOCK
from .metrics import PipelineMetrics
from .skeleton import MHRSkeletonAdapter
from .tracking import PersonTargetTracker, TargetSelection
from .types import SkeletonFrame

_T = TypeVar("_T")


@dataclass(slots=True)
class _SubmittedFrame:
    image_rgb: np.ndarray
    frame_id: int
    source_timestamp_ns: int
    submit_monotonic_ns: int


@dataclass(slots=True)
class _DetectedFrame:
    input_frame: _SubmittedFrame
    image_rgb: np.ndarray
    detection_result: dict[str, object]
    detection_start_ns: int
    detection_end_ns: int
    target_selection: TargetSelection | None = None


class _LatestFrameSlot(Generic[_T]):
    def __init__(self):
        self._condition = threading.Condition()
        self._frame: _T | None = None
        self._closed = False

    def put(self, frame: _T) -> bool:
        with self._condition:
            if self._closed:
                raise RuntimeError("Cannot submit to a closed frame slot")
            overwritten = self._frame is not None
            self._frame = frame
            self._condition.notify()
            return overwritten

    def get(self, timeout_s: float = 0.1) -> _T | None:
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


class _LatestFrameBatchSlot(Generic[_T]):
    """Keep only the newest complete temporal batch while inference is busy."""

    def __init__(self, batch_size: int):
        if batch_size <= 1:
            raise ValueError("batch_size must be greater than one")
        self.batch_size = batch_size
        self._condition = threading.Condition()
        self._frames = deque(maxlen=batch_size)
        self._closed = False

    def put(self, frame: _T) -> bool:
        with self._condition:
            if self._closed:
                raise RuntimeError("Cannot submit to a closed frame slot")
            overwritten = len(self._frames) == self.batch_size
            self._frames.append(frame)
            if len(self._frames) == self.batch_size:
                self._condition.notify()
            return overwritten

    def put_batch(self, frames: list[_T]) -> int:
        """Atomically replace pending work with one complete batch."""

        if len(frames) != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} frames, got {len(frames)}")
        with self._condition:
            if self._closed:
                raise RuntimeError("Cannot submit to a closed frame slot")
            overwritten = len(self._frames)
            self._frames.clear()
            self._frames.extend(frames)
            self._condition.notify()
            return overwritten

    def get(self, timeout_s: float = 0.1) -> list[_T] | None:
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


class SkeletonTeleopPipeline:
    """Transport-free, bounded matrix submission and skeleton inference."""

    def __init__(
        self,
        *,
        estimator,
        camera_intrinsics: np.ndarray | torch.Tensor,
        on_skeleton: Callable[[SkeletonFrame], None] | None = None,
        on_tracking_state: Callable[[TargetSelection, int], None] | None = None,
        joint_set: str = "teleop",
        skeleton_adapter=None,
        smoothing_time_constant_ms: float = 35.0,
        bbox_threshold: float = 0.5,
        hand_box_source: str = "yolo_pose",
        inference_mode: str = "full",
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
        if on_skeleton is not None and not callable(on_skeleton):
            raise TypeError("on_skeleton must be callable")
        if on_tracking_state is not None and not callable(on_tracking_state):
            raise TypeError("on_tracking_state must be callable")
        self.on_skeleton = on_skeleton
        self.on_tracking_state = on_tracking_state
        if inference_mode not in ("full", "body"):
            raise ValueError("inference_mode must be full or body")
        self.inference_mode = inference_mode
        self.camera_intrinsics = torch.as_tensor(camera_intrinsics, dtype=torch.float32)
        if self.camera_intrinsics.shape == (3, 3):
            self.camera_intrinsics = self.camera_intrinsics.unsqueeze(0)
        if self.camera_intrinsics.shape != (1, 3, 3):
            raise ValueError(
                f"camera_intrinsics must be (3,3) or (1,3,3), got {self.camera_intrinsics.shape}"
            )

        self.adapter = skeleton_adapter or MHRSkeletonAdapter(
            estimator.mhr_joint_names, estimator.mhr_joint_parents, joint_set
        )
        self.estimator_output_type = self.adapter.estimator_output_type
        self.filter = CausalSkeletonFilter(smoothing_time_constant_ms)
        self.bbox_threshold = bbox_threshold
        self.hand_box_source = hand_box_source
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
        self._last_tracking_notification: tuple[object, ...] | None = None

        self.metrics = PipelineMetrics()
        self._slot: _LatestFrameSlot | _LatestFrameBatchSlot = (
            _LatestFrameSlot()
            if temporal_batch_size == 1
            else _LatestFrameBatchSlot(temporal_batch_size)
        )
        if prefetch_detections:
            self._input_slot: _LatestFrameSlot | _LatestFrameBatchSlot = (
                _LatestFrameSlot()
                if temporal_batch_size == 1
                else _LatestFrameBatchSlot(temporal_batch_size)
            )
        else:
            self._input_slot = self._slot
        self._detection_stream = (
            torch.cuda.Stream()
            if prefetch_detections and torch.cuda.is_available()
            else None
        )
        self._running = threading.Event()
        self._detection_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None
        self._exception: BaseException | None = None
        self._output_condition = threading.Condition()
        self._latest_output: SkeletonFrame | None = None
        self._submission_lock = threading.RLock()
        self._next_frame_id = 0
        self._last_source_timestamp_ns: int | None = None
        self._input_shape: tuple[int, int, int] | None = None
        self._input_closed = False
        self._started = False
        self._closed = False

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    def _validated_image_rgb(self, image_rgb: np.ndarray, *, copy: bool) -> np.ndarray:
        if not isinstance(image_rgb, np.ndarray):
            raise TypeError("image_rgb must be a NumPy array")
        if image_rgb.dtype != np.uint8:
            raise TypeError(f"image_rgb must have dtype uint8, got {image_rgb.dtype}")
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(
                "image_rgb must have shape (height, width, 3), "
                f"got {image_rgb.shape}"
            )
        if image_rgb.shape[0] == 0 or image_rgb.shape[1] == 0:
            raise ValueError("image_rgb dimensions must be non-zero")
        with self._submission_lock:
            shape = tuple(int(value) for value in image_rgb.shape)
            if self._input_shape is None:
                self._input_shape = shape
            elif shape != self._input_shape:
                raise ValueError(
                    f"Input shape changed from {self._input_shape} to {shape}; "
                    "camera intrinsics are fixed for one pipeline instance"
                )
        if copy:
            return np.array(image_rgb, dtype=np.uint8, order="C", copy=True)
        return np.ascontiguousarray(image_rgb)

    def submit_frame(self, image_rgb: np.ndarray, timestamp_ns: int) -> int:
        """Submit one RGB uint8 HWC image without waiting for inference.

        The image is copied so the caller can immediately reuse its buffer.
        Only the newest pending frame or complete temporal batch is retained.
        Timestamps must be integer nanoseconds and strictly increase.
        """

        submit_ns = time.perf_counter_ns()
        with self._submission_lock:
            if not self._started:
                raise RuntimeError("Call start() before submit_frame()")
            if not self._running.is_set():
                self.raise_if_failed()
                raise RuntimeError("Pipeline is not running")
            if self._input_closed:
                raise RuntimeError("Pipeline input is closed")
            if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, Integral):
                raise TypeError("timestamp_ns must be an integer number of nanoseconds")
            timestamp_ns = int(timestamp_ns)
            if timestamp_ns < 0:
                raise ValueError("timestamp_ns must be non-negative")
            if (
                self._last_source_timestamp_ns is not None
                and timestamp_ns <= self._last_source_timestamp_ns
            ):
                raise ValueError(
                    "timestamp_ns must strictly increase within a pipeline stream"
                )

            owned_image = self._validated_image_rgb(image_rgb, copy=True)
            frame_id = self._next_frame_id
            frame = _SubmittedFrame(
                image_rgb=owned_image,
                frame_id=frame_id,
                source_timestamp_ns=timestamp_ns,
                submit_monotonic_ns=submit_ns,
            )
            overwritten = self._input_slot.put(frame)
            self._next_frame_id += 1
            self._last_source_timestamp_ns = timestamp_ns
            self.metrics.increment("submitted")
            if overwritten:
                self.metrics.increment("overwritten")
                self.metrics.increment("input_overwritten")
            return frame_id

    def close_input(self) -> None:
        """Signal that no more matrices will be submitted and drain pending work."""

        with self._submission_lock:
            if not self._started:
                raise RuntimeError("Call start() before close_input()")
            if self._input_closed:
                return
            self._input_closed = True
            self._input_slot.close()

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

        notify_tracking = False
        with self._target_control_lock:
            selection = self.target_tracker.update(
                detection_result, image_rgb, timestamp_ns
            )
            notification = (
                selection.state,
                selection.track_id,
                selection.reason,
                selection.candidate_count,
            )
            if notification != self._last_tracking_notification:
                self._last_tracking_notification = notification
                notify_tracking = True
        if notify_tracking and self.on_tracking_state is not None:
            self.on_tracking_state(selection, timestamp_ns)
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
            self.adapter.reset()
            self._last_filter_track_id = None
            self._last_tracking_notification = None

    def warmup(self, image_rgb: np.ndarray, iterations: int = 2) -> bool:
        """Warm model shapes with one RGB uint8 HWC matrix before start()."""

        if self._started:
            raise RuntimeError("warmup() must be called before start()")
        image_rgb = self._validated_image_rgb(image_rgb, copy=False)
        warmup_tracker = (
            PersonTargetTracker(
                initial_strategy=self.target_tracker.initial_strategy,
                max_gap_ms=self.target_tracker.max_gap_ms,
                max_association_cost=self.target_tracker.max_association_cost,
                min_association_margin=self.target_tracker.min_association_margin,
            )
            if self.target_tracker is not None
            else None
        )
        outputs = []
        for iteration in range(max(iterations, 0)):
            if warmup_tracker is not None:
                detection_result = self.estimator.detect_one_image(
                    image_rgb, bbox_thr=self.bbox_threshold
                )
                selected_detection = warmup_tracker.update(
                    detection_result, image_rgb, iteration
                ).detection_result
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
                    inference_type=self.inference_mode,
                    output_type=self.estimator_output_type,
                )
            elif self.temporal_batch_size == 1:
                outputs = self.estimator.process_one_image(
                    image_rgb,
                    cam_int=self.camera_intrinsics,
                    bbox_thr=self.bbox_threshold,
                    hand_box_source=self.hand_box_source,
                    inference_type=self.inference_mode,
                    output_type=self.estimator_output_type,
                    require_single_person=self.strict_single_person,
                )
            else:
                images = np.repeat(image_rgb[None], self.temporal_batch_size, axis=0)
                outputs = self.estimator.process_image_batch(
                    images,
                    cam_int=self.camera_intrinsics,
                    bbox_thr=self.bbox_threshold,
                    hand_box_source=self.hand_box_source,
                    inference_type=self.inference_mode,
                    output_type=self.estimator_output_type,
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
            for index, raw in enumerate(outputs):
                now_ns = time.perf_counter_ns()
                self.adapter.convert(
                    raw,
                    frame_id=index,
                    source_timestamp_ns=index,
                    submit_monotonic_ns=now_ns,
                    output_monotonic_ns=now_ns,
                    inference_ms=0.0,
                )
        self.adapter.reset()
        return len(outputs) == self.temporal_batch_size

    def _detection_loop(self) -> None:
        try:
            while self._running.is_set() or not self._input_slot.closed:
                slot_output = self._input_slot.get(timeout_s=0.1)
                if slot_output is None:
                    if self._input_slot.closed:
                        break
                    continue
                input_frames = (
                    [slot_output] if self.temporal_batch_size == 1 else slot_output
                )

                detected_batch = []
                for input_frame in input_frames:
                    image_rgb = input_frame.image_rgb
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
                        input_frame.source_timestamp_ns,
                    )
                    if selected_detection is None:
                        detected_batch = []
                        break
                    detected_batch.append(
                        _DetectedFrame(
                            input_frame=input_frame,
                            image_rgb=image_rgb,
                            detection_result=selected_detection,
                            detection_start_ns=detection_start_ns,
                            detection_end_ns=detection_end_ns,
                            target_selection=target_selection,
                        )
                    )
                if not detected_batch:
                    continue
                if self.temporal_batch_size == 1:
                    if self._slot.put(detected_batch[0]):
                        self.metrics.increment("overwritten")
                        self.metrics.increment("pose_overwritten")
                else:
                    assert isinstance(self._slot, _LatestFrameBatchSlot)
                    overwritten = self._slot.put_batch(detected_batch)
                    if overwritten:
                        self.metrics.increment("overwritten", overwritten)
                        self.metrics.increment("pose_overwritten", overwritten)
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
                    input_frames = [item.input_frame for item in detected_items]
                    images_rgb = [item.image_rgb for item in detected_items]
                elif self.target_tracker is not None:
                    input_frames = slot_items
                    images_rgb = [frame.image_rgb for frame in input_frames]
                    selection_failed = False
                    for input_frame, image_rgb in zip(input_frames, images_rgb):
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
                            input_frame.source_timestamp_ns,
                        )
                        if selected_detection is None:
                            selection_failed = True
                            break
                        detected_items.append(
                            _DetectedFrame(
                                input_frame=input_frame,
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
                    input_frames = slot_items
                    images_rgb = [frame.image_rgb for frame in input_frames]
                detection_results = (
                    [item.detection_result for item in detected_items]
                    if external_detection
                    else None
                )
                target_selections = (
                    [item.target_selection for item in detected_items]
                    if external_detection
                    else [None for _ in input_frames]
                )
                inference_start_ns = time.perf_counter_ns()
                if external_detection:
                    outputs = self.estimator.process_image_batch(
                        np.stack(images_rgb, axis=0),
                        detection_results=detection_results,
                        cam_int=self.camera_intrinsics,
                        bbox_thr=self.bbox_threshold,
                        hand_box_source=self.hand_box_source,
                        inference_type=self.inference_mode,
                        output_type=self.estimator_output_type,
                    )
                elif self.temporal_batch_size == 1:
                    outputs = self.estimator.process_one_image(
                        images_rgb[0],
                        cam_int=self.camera_intrinsics,
                        bbox_thr=self.bbox_threshold,
                        hand_box_source=self.hand_box_source,
                        inference_type=self.inference_mode,
                        output_type=self.estimator_output_type,
                        require_single_person=self.strict_single_person,
                    )
                else:
                    outputs = self.estimator.process_image_batch(
                        np.stack(images_rgb, axis=0),
                        cam_int=self.camera_intrinsics,
                        bbox_thr=self.bbox_threshold,
                        hand_box_source=self.hand_box_source,
                        inference_type=self.inference_mode,
                        output_type=self.estimator_output_type,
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
                                - item.input_frame.submit_monotonic_ns,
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
                    if len(measured_detection_ms) != len(input_frames):
                        measured_detection_ms = (0.0,) * len(input_frames)
                    detection_times_ms = list(measured_detection_ms)
                    for detection_ms in detection_times_ms:
                        self.metrics.record_detection(detection_ms)
                    pose_ms = max(inference_ms - sum(detection_times_ms), 0.0)
                    pose_start_ns = inference_end_ns - int(pose_ms * 1e6)
                    detection_cursor_ns = inference_start_ns
                    queue_times_ms = []
                    for input_frame, detection_ms in zip(
                        input_frames, detection_times_ms
                    ):
                        detection_end_ns = detection_cursor_ns + int(detection_ms * 1e6)
                        queue_times_ms.append(
                            (
                                max(
                                    detection_cursor_ns
                                    - input_frame.submit_monotonic_ns,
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
                if len(outputs) != len(input_frames):
                    self.metrics.increment("multi_person")
                    raise RuntimeError(
                        f"Expected {len(input_frames)} skeletal outputs, got {len(outputs)}"
                    )
                for index, (input_frame, raw, target_selection) in enumerate(
                    zip(input_frames, outputs, target_selections)
                ):
                    output_ns = time.perf_counter_ns()
                    skeleton = self.adapter.convert(
                        raw,
                        frame_id=input_frame.frame_id,
                        source_timestamp_ns=input_frame.source_timestamp_ns,
                        submit_monotonic_ns=input_frame.submit_monotonic_ns,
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
                                self.adapter.reset()
                                self._last_filter_track_id = target_selection.track_id
                        skeleton = self.filter.update(skeleton)
                        skeleton = replace(
                            skeleton, output_monotonic_ns=time.perf_counter_ns()
                        )
                    self.metrics.record(
                        pose_ms=pose_ms,
                        queue_ms=queue_times_ms[index],
                        latency_ms=skeleton.latency_ms,
                        conversion_ms=skeleton.conversion_ms,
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
        if self._closed:
            raise RuntimeError("Pipeline is closed")
        if self._running.is_set():
            raise RuntimeError("Pipeline is already running")
        if self._started:
            raise RuntimeError("Pipeline instances cannot be restarted")
        self._started = True
        self.metrics.reset()
        self._running.set()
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

    def wait_for_output(
        self, after_frame_id: int = -1, timeout_s: float | None = None
    ) -> SkeletonFrame | None:
        if not self._started:
            raise RuntimeError("Call start() before wait_for_output()")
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

    def wait(self) -> None:
        """Wait for closed input to drain and raise any worker failure."""

        if not self._started:
            raise RuntimeError("Call start() before wait()")
        if self._running.is_set() and not self._input_closed:
            raise RuntimeError("Call close_input() before wait()")
        if not self._input_closed:
            self.close_input()
        if self._detection_thread is not None:
            self._detection_thread.join()
        if self._inference_thread is not None:
            self._inference_thread.join()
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
        with self._submission_lock:
            self._input_closed = True
            self._input_slot.close()
        if self._detection_thread is not None:
            self._detection_thread.join()
        elif self._input_slot is not self._slot:
            self._slot.close()
        if self._inference_thread is not None:
            self._inference_thread.join()

    def close(self) -> None:
        self.stop()
