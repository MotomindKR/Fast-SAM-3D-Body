from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from fastsam_service.proto import skeleton_pb2


@dataclass(frozen=True, slots=True)
class SkeletonStreamInfo:
    schema_version: int
    stream_instance_id: str
    joint_names: tuple[str, ...]
    joint_parents: np.ndarray
    root_index: int
    coordinate_frame: str
    position_units: str
    inference_profile: str
    inference_mode: str
    joint_set: str
    body_representation: str
    converter: str

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)


@dataclass(frozen=True, slots=True)
class SkeletonSnapshot:
    stream_instance_id: str
    frame_id: int
    source_timestamp_ns: int
    output_monotonic_ns: int
    root_translation: np.ndarray
    joint_positions: np.ndarray
    local_joint_quaternions: np.ndarray
    global_joint_quaternions: np.ndarray
    joint_confidence: np.ndarray
    tracking_confidence: float
    tracking_state: str
    track_id: int | None
    pipeline_latency_ms: float
    rectification_ms: float
    conversion_ms: float | None
    received_monotonic_ns: int


@dataclass(frozen=True, slots=True)
class TrackingSnapshot:
    stream_instance_id: str
    source_timestamp_ns: int
    state: str
    track_id: int | None
    association_confidence: float | None
    target_age_frames: int
    candidate_count: int
    reason: str
    received_monotonic_ns: int


def _immutable_array(
    values: object, dtype: np.dtype, shape: tuple[int, ...]
) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    expected_size = math.prod(shape)
    if array.size != expected_size:
        raise ValueError(
            f"received {array.size} values, expected {expected_size} for shape {shape}"
        )
    array = np.array(array.reshape(shape), copy=True, order="C")
    if not np.isfinite(array).all():
        raise ValueError("skeleton message contains non-finite values")
    array.setflags(write=False)
    return array


def _validate_hierarchy(parents: np.ndarray, root_index: int) -> None:
    joint_count = int(parents.size)
    if not 0 <= root_index < joint_count:
        raise ValueError("StreamInfo root_index is outside the joint array")
    if int(parents[root_index]) != -1:
        raise ValueError("StreamInfo root joint must have parent -1")
    for index, parent in enumerate(parents.tolist()):
        if parent < -1 or parent >= joint_count:
            raise ValueError(
                f"StreamInfo parent for joint {index} is invalid: {parent}"
            )
        if parent == index:
            raise ValueError(f"StreamInfo joint {index} is its own parent")
        visited: set[int] = set()
        cursor = index
        while cursor != -1:
            if cursor in visited:
                raise ValueError("StreamInfo joint hierarchy contains a cycle")
            visited.add(cursor)
            cursor = int(parents[cursor])


def parse_stream_info(message: skeleton_pb2.StreamInfo) -> SkeletonStreamInfo:
    if message.schema_version != 1:
        raise ValueError(
            f"Unsupported skeleton schema version {message.schema_version}; expected 1"
        )
    if not message.stream_instance_id:
        raise ValueError("StreamInfo has no stream_instance_id")
    joint_names = tuple(message.joint_names)
    if not joint_names or any(not name for name in joint_names):
        raise ValueError("StreamInfo must contain non-empty joint names")
    if len(set(joint_names)) != len(joint_names):
        raise ValueError("StreamInfo joint names must be unique")
    parents = _immutable_array(
        message.joint_parents,
        np.dtype(np.int32),
        (len(joint_names),),
    )
    root_index = int(message.root_index)
    _validate_hierarchy(parents, root_index)
    if message.coordinate_frame != "camera_opencv":
        raise ValueError(
            "Unsupported coordinate frame "
            f"{message.coordinate_frame!r}; expected 'camera_opencv'"
        )
    if message.position_units != "meters":
        raise ValueError(
            f"Unsupported position units {message.position_units!r}; expected 'meters'"
        )
    if message.quaternion_order != "xyzw":
        raise ValueError(
            f"Unsupported quaternion order {message.quaternion_order!r}; expected 'xyzw'"
        )
    if message.body_representation != "smplx_body_22":
        representation = message.body_representation or "legacy_mhr"
        raise ValueError(
            "Unsupported body representation "
            f"{representation!r}; expected 'smplx_body_22'"
        )
    # The field was added to schema v1 after the original full-only service.
    # An absent proto3 string from an older server therefore means "full".
    inference_mode = message.inference_mode or "full"
    if inference_mode not in ("full", "body"):
        raise ValueError(
            f"Unsupported inference mode {inference_mode!r}; "
            "expected 'full' or 'body'"
        )
    return SkeletonStreamInfo(
        schema_version=int(message.schema_version),
        stream_instance_id=message.stream_instance_id,
        joint_names=joint_names,
        joint_parents=parents,
        root_index=root_index,
        coordinate_frame=message.coordinate_frame,
        position_units=message.position_units,
        inference_profile=message.inference_profile,
        inference_mode=inference_mode,
        joint_set=message.joint_set,
        body_representation=message.body_representation,
        converter=message.converter,
    )


def parse_skeleton_frame(
    message: skeleton_pb2.SkeletonFrame,
    info: SkeletonStreamInfo,
) -> SkeletonSnapshot:
    joint_count = info.joint_count
    root_translation = _immutable_array(
        message.root_translation, np.dtype(np.float32), (3,)
    )
    positions = _immutable_array(
        message.joint_positions, np.dtype(np.float32), (joint_count, 3)
    )
    confidence = _immutable_array(
        message.joint_confidence, np.dtype(np.float32), (joint_count,)
    )
    # Validate arrays not consumed by this viewer as well, so a schema mismatch
    # fails clearly instead of silently rendering misleading geometry.
    local_quaternions = _immutable_array(
        message.local_joint_quaternions,
        np.dtype(np.float32),
        (joint_count, 4),
    )
    global_quaternions = _immutable_array(
        message.global_joint_quaternions,
        np.dtype(np.float32),
        (joint_count, 4),
    )
    tracking_confidence = float(message.tracking_confidence)
    pipeline_latency_ms = float(message.pipeline_latency_ms)
    rectification_ms = float(message.rectification_ms)
    conversion_ms = (
        float(message.conversion_ms) if message.HasField("conversion_ms") else None
    )
    scalar_values = [tracking_confidence, pipeline_latency_ms, rectification_ms]
    if conversion_ms is not None:
        scalar_values.append(conversion_ms)
    if not all(math.isfinite(value) for value in scalar_values):
        raise ValueError("Skeleton frame contains non-finite scalar values")
    return SkeletonSnapshot(
        stream_instance_id=info.stream_instance_id,
        frame_id=int(message.frame_id),
        source_timestamp_ns=int(message.source_timestamp_ns),
        output_monotonic_ns=int(message.output_monotonic_ns),
        root_translation=root_translation,
        joint_positions=positions,
        local_joint_quaternions=local_quaternions,
        global_joint_quaternions=global_quaternions,
        joint_confidence=confidence,
        tracking_confidence=tracking_confidence,
        tracking_state=message.tracking_state,
        track_id=int(message.track_id) if message.HasField("track_id") else None,
        pipeline_latency_ms=pipeline_latency_ms,
        rectification_ms=rectification_ms,
        conversion_ms=conversion_ms,
        received_monotonic_ns=time.monotonic_ns(),
    )


def parse_tracking_event(
    message: skeleton_pb2.TrackingStateEvent,
    info: SkeletonStreamInfo,
) -> TrackingSnapshot:
    if message.stream_instance_id != info.stream_instance_id:
        raise ValueError("Tracking event belongs to a different stream instance")
    valid_states = {
        "UNLOCKED",
        "ACQUIRED",
        "TRACKING",
        "OCCLUDED",
        "AMBIGUOUS",
        "REACQUIRED",
        "LOST",
    }
    if message.state not in valid_states:
        raise ValueError(f"Unsupported tracking state {message.state!r}")
    if not message.reason:
        raise ValueError("Tracking event has no reason")
    association_confidence = (
        float(message.association_confidence)
        if message.HasField("association_confidence")
        else None
    )
    if association_confidence is not None and (
        not math.isfinite(association_confidence)
        or not 0.0 <= association_confidence <= 1.0
    ):
        raise ValueError("Tracking association confidence must be in [0,1]")
    return TrackingSnapshot(
        stream_instance_id=message.stream_instance_id,
        source_timestamp_ns=int(message.source_timestamp_ns),
        state=message.state,
        track_id=int(message.track_id) if message.HasField("track_id") else None,
        association_confidence=association_confidence,
        target_age_frames=int(message.target_age_frames),
        candidate_count=int(message.candidate_count),
        reason=message.reason,
        received_monotonic_ns=time.monotonic_ns(),
    )


def parse_stream_event(
    message: skeleton_pb2.StreamEvent,
    info: SkeletonStreamInfo,
) -> SkeletonSnapshot | TrackingSnapshot:
    event_type = message.WhichOneof("event")
    if event_type == "skeleton":
        return parse_skeleton_frame(message.skeleton, info)
    if event_type == "tracking":
        return parse_tracking_event(message.tracking, info)
    raise ValueError("StreamEvent has no event payload")
