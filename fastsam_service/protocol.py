from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING
import uuid

import numpy as np

from teleop import SkeletonFrame
from teleop.tracking import TargetSelection

from .config import LoadedServiceConfig
from .proto import skeleton_pb2
from .rectification import CameraRectifier

if TYPE_CHECKING:
    from teleop import SkeletonTeleopPipeline


def _flat_float(values: np.ndarray) -> list[float]:
    return values.reshape(-1).tolist()


def skeleton_frame_message(
    frame: SkeletonFrame, *, rectification_ms: float
) -> skeleton_pb2.SkeletonFrame:
    message = skeleton_pb2.SkeletonFrame(
        frame_id=frame.frame_id,
        source_timestamp_ns=frame.source_timestamp_ns,
        submit_monotonic_ns=frame.submit_monotonic_ns,
        output_monotonic_ns=frame.output_monotonic_ns,
        root_translation=_flat_float(frame.root_translation),
        joint_positions=_flat_float(frame.joint_positions),
        local_joint_quaternions=_flat_float(frame.local_joint_quaternions),
        global_joint_quaternions=_flat_float(frame.global_joint_quaternions),
        joint_confidence=_flat_float(frame.joint_confidence),
        tracking_confidence=frame.tracking_confidence,
        tracking_state=frame.tracking_state,
        pipeline_latency_ms=frame.latency_ms,
        rectification_ms=rectification_ms,
    )
    if frame.track_id is not None:
        message.track_id = frame.track_id
    if frame.association_confidence is not None:
        message.association_confidence = frame.association_confidence
    if frame.target_age_frames is not None:
        message.target_age_frames = frame.target_age_frames
    if frame.detection_ms is not None:
        message.detection_ms = frame.detection_ms
    if frame.queue_ms is not None:
        message.queue_ms = frame.queue_ms
    if frame.pose_ms is not None:
        message.pose_ms = frame.pose_ms
    if frame.conversion_ms is not None:
        message.conversion_ms = frame.conversion_ms
    return message


def tracking_state_message(
    selection: TargetSelection,
    *,
    stream_instance_id: str,
    source_timestamp_ns: int,
    event_monotonic_ns: int | None = None,
) -> skeleton_pb2.TrackingStateEvent:
    """Serialize a detector-state transition independently of pose output."""

    message = skeleton_pb2.TrackingStateEvent(
        stream_instance_id=stream_instance_id,
        source_timestamp_ns=source_timestamp_ns,
        event_monotonic_ns=(
            time.perf_counter_ns() if event_monotonic_ns is None else event_monotonic_ns
        ),
        state=selection.state,
        target_age_frames=selection.target_age_frames,
        candidate_count=selection.candidate_count,
        reason=selection.reason,
    )
    if selection.track_id is not None:
        message.track_id = selection.track_id
    if selection.association_confidence is not None:
        message.association_confidence = selection.association_confidence
    return message


def stream_info_message(
    loaded: LoadedServiceConfig,
    rectifier: CameraRectifier,
    pipeline: "SkeletonTeleopPipeline",
    *,
    instance_id: str | None = None,
) -> skeleton_pb2.StreamInfo:
    config = loaded.config
    adapter = pipeline.adapter
    camera = skeleton_pb2.CameraCalibration(
        model=config.camera.model,
        input_width=config.camera.input_width,
        input_height=config.camera.input_height,
        raw_camera_matrix=rectifier.raw_camera_matrix.reshape(-1).tolist(),
        distortion=rectifier.distortion.reshape(-1).tolist(),
        output_width=config.camera.rectification.output_width,
        output_height=config.camera.rectification.output_height,
        rectified_camera_matrix=rectifier.camera_matrix.astype(np.float64)
        .reshape(-1)
        .tolist(),
        balance=config.camera.rectification.balance,
    )
    return skeleton_pb2.StreamInfo(
        schema_version=1,
        stream_instance_id=instance_id or str(uuid.uuid4()),
        config_sha256=loaded.sha256,
        joint_names=adapter.joint_names,
        joint_parents=adapter.joint_parents.tolist(),
        root_index=adapter.root_index,
        coordinate_frame="camera_opencv",
        quaternion_order="xyzw",
        global_quaternion_semantics=adapter.global_quaternion_semantics,
        local_quaternion_semantics=adapter.local_quaternion_semantics,
        position_units="meters",
        inference_profile=config.inference.profile,
        joint_set=adapter.joint_set,
        camera=camera,
        inference_mode=config.inference.inference_mode,
        body_representation=adapter.body_representation,
        converter=(
            "learned_mhr2smpl_multiview_single_view"
            if adapter.body_representation == "smplx_body_22"
            else "native"
        ),
    )


def finite_or_zero(value: float | int) -> float:
    converted = float(value)
    return converted if math.isfinite(converted) else 0.0
