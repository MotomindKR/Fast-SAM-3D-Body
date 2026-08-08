from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class VideoFrame:
    """A frame with both source and local acquisition clocks."""

    image_bgr: np.ndarray
    frame_id: int
    source_timestamp_ns: int
    capture_monotonic_ns: int


@dataclass(slots=True)
class SkeletonFrame:
    """One timestamped native-MHR skeletal estimate.

    Positions use meters. Quaternions use xyzw component order. The default
    coordinate frame is OpenCV camera space: +x right, +y down, +z forward.
    """

    frame_id: int
    source_timestamp_ns: int
    capture_monotonic_ns: int
    publish_monotonic_ns: int
    joint_names: tuple[str, ...]
    joint_parents: np.ndarray
    root_index: int
    root_translation: np.ndarray
    joint_positions: np.ndarray
    local_joint_quaternions: np.ndarray
    global_joint_quaternions: np.ndarray
    joint_confidence: np.ndarray
    tracking_confidence: float
    inference_ms: float
    detection_ms: float | None = None
    queue_ms: float | None = None
    pose_ms: float | None = None
    coordinate_frame: str = "camera_opencv"
    tracking_state: str = "TRACKING"
    track_id: int | None = None
    association_confidence: float | None = None
    target_age_frames: int | None = None

    @property
    def latency_ms(self) -> float:
        return (self.publish_monotonic_ns - self.capture_monotonic_ns) / 1e6

    def metadata(self) -> dict[str, Any]:
        """Return JSON-safe scalar/schema metadata; arrays remain binary payloads."""

        joint_count = len(self.joint_names)
        return {
            "version": 1,
            "frame_id": self.frame_id,
            "source_timestamp_ns": self.source_timestamp_ns,
            "capture_monotonic_ns": self.capture_monotonic_ns,
            "publish_monotonic_ns": self.publish_monotonic_ns,
            "coordinate_frame": self.coordinate_frame,
            "quaternion_order": "xyzw",
            "global_quaternion_semantics": "mhr_joint_frame_to_camera",
            "local_quaternion_semantics": "joint_to_published_parent",
            "position_units": "meters",
            "joint_names": list(self.joint_names),
            "joint_parents": self.joint_parents.tolist(),
            "root_index": self.root_index,
            "tracking_confidence": self.tracking_confidence,
            "tracking_state": self.tracking_state,
            "track_id": self.track_id,
            "association_confidence": self.association_confidence,
            "target_age_frames": self.target_age_frames,
            # inference_ms is retained as a compatibility alias for pose_ms.
            "inference_ms": self.inference_ms,
            "detection_ms": self.detection_ms,
            "queue_ms": self.queue_ms,
            "pose_ms": self.pose_ms,
            "latency_ms": self.latency_ms,
            "payload_dtype": "float32",
            "payloads": [
                {"name": "root_translation", "shape": [3]},
                {"name": "joint_positions", "shape": [joint_count, 3]},
                {"name": "local_joint_quaternions", "shape": [joint_count, 4]},
                {"name": "global_joint_quaternions", "shape": [joint_count, 4]},
                {"name": "joint_confidence", "shape": [joint_count]},
            ],
        }
