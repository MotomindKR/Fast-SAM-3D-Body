from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .types import SkeletonFrame


def _normalized_lerp(
    previous: np.ndarray, current: np.ndarray, alpha: float
) -> np.ndarray:
    """Shortest-arc normalized quaternion interpolation for xyzw arrays."""

    current = current.copy()
    signs = np.sum(previous * current, axis=-1, keepdims=True)
    current = np.where(signs < 0.0, -current, current)
    blended = previous + alpha * (current - previous)
    norms = np.linalg.norm(blended, axis=-1, keepdims=True)
    return blended / np.maximum(norms, 1e-8)


class CausalSkeletonFilter:
    """Timestamp-aware exponential filtering without adding a frame queue."""

    def __init__(self, time_constant_ms: float = 35.0):
        if time_constant_ms < 0:
            raise ValueError("time_constant_ms must be non-negative")
        self.time_constant_s = time_constant_ms / 1000.0
        self._previous: SkeletonFrame | None = None

    def reset(self) -> None:
        self._previous = None

    def update(self, frame: SkeletonFrame) -> SkeletonFrame:
        previous = self._previous
        if previous is None or previous.joint_names != frame.joint_names:
            self._previous = frame
            return frame

        dt = max(
            (frame.source_timestamp_ns - previous.source_timestamp_ns) / 1e9,
            0.0,
        )
        if self.time_constant_s == 0.0 or dt <= 0.0:
            alpha = 1.0
        else:
            alpha = 1.0 - math.exp(-dt / self.time_constant_s)

        positions = previous.joint_positions + alpha * (
            frame.joint_positions - previous.joint_positions
        )
        local_quaternions = _normalized_lerp(
            previous.local_joint_quaternions, frame.local_joint_quaternions, alpha
        ).astype(np.float32)
        global_quaternions = _normalized_lerp(
            previous.global_joint_quaternions, frame.global_joint_quaternions, alpha
        ).astype(np.float32)
        confidence = previous.joint_confidence + alpha * (
            frame.joint_confidence - previous.joint_confidence
        )

        filtered = replace(
            frame,
            root_translation=positions[frame.root_index].copy(),
            joint_positions=np.ascontiguousarray(positions, dtype=np.float32),
            local_joint_quaternions=np.ascontiguousarray(local_quaternions),
            global_joint_quaternions=np.ascontiguousarray(global_quaternions),
            joint_confidence=np.ascontiguousarray(confidence, dtype=np.float32),
        )
        self._previous = filtered
        return filtered
