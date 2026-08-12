from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .types import SkeletonFrame

# Deformation-only twist joints and facial joints are excluded. Wrist twist is
# retained because forearm pronation is important for robot manipulation.
TELEOP_JOINT_NAMES = (
    "root",
    "l_upleg",
    "l_lowleg",
    "l_foot",
    "l_talocrural",
    "l_subtalar",
    "l_transversetarsal",
    "l_ball",
    "r_upleg",
    "r_lowleg",
    "r_foot",
    "r_talocrural",
    "r_subtalar",
    "r_transversetarsal",
    "r_ball",
    "c_spine0",
    "c_spine1",
    "c_spine2",
    "c_spine3",
    "c_neck",
    "c_head",
    "r_clavicle",
    "r_uparm",
    "r_lowarm",
    "r_wrist_twist",
    "r_wrist",
    "r_pinky0",
    "r_pinky1",
    "r_pinky2",
    "r_pinky3",
    "r_ring1",
    "r_ring2",
    "r_ring3",
    "r_middle1",
    "r_middle2",
    "r_middle3",
    "r_index1",
    "r_index2",
    "r_index3",
    "r_thumb0",
    "r_thumb1",
    "r_thumb2",
    "r_thumb3",
    "l_clavicle",
    "l_uparm",
    "l_lowarm",
    "l_wrist_twist",
    "l_wrist",
    "l_pinky0",
    "l_pinky1",
    "l_pinky2",
    "l_pinky3",
    "l_ring1",
    "l_ring2",
    "l_ring3",
    "l_middle1",
    "l_middle2",
    "l_middle3",
    "l_index1",
    "l_index2",
    "l_index3",
    "l_thumb0",
    "l_thumb1",
    "l_thumb2",
    "l_thumb3",
)


def _selected_parents(
    selected_indices: np.ndarray, native_parents: np.ndarray
) -> np.ndarray:
    selected_lookup = {
        int(native): output for output, native in enumerate(selected_indices)
    }
    parents = np.full(len(selected_indices), -1, dtype=np.int32)

    for output_index, native_index in enumerate(selected_indices):
        parent = int(native_parents[native_index])
        visited = set()
        while parent >= 0 and parent not in selected_lookup:
            if parent in visited:
                raise ValueError("Cycle in MHR skeleton hierarchy")
            visited.add(parent)
            parent = int(native_parents[parent])
        if parent in selected_lookup:
            parents[output_index] = selected_lookup[parent]
    return parents


def _joint_confidence(
    names: Sequence[str],
    person_confidence: float,
    detector_confidence: np.ndarray | None,
) -> np.ndarray:
    result = np.full(len(names), person_confidence, dtype=np.float32)
    if detector_confidence is None or detector_confidence.shape != (17,):
        return result

    coco = {
        "l_uparm": 5,
        "l_lowarm": 7,
        "l_wrist": 9,
        "r_uparm": 6,
        "r_lowarm": 8,
        "r_wrist": 10,
        "l_upleg": 11,
        "l_lowleg": 13,
        "l_foot": 15,
        "r_upleg": 12,
        "r_lowleg": 14,
        "r_foot": 16,
        "c_head": 0,
    }
    torso_confidence = float(
        np.mean(detector_confidence[[5, 6, 11, 12]], dtype=np.float32)
    )
    left_hand_confidence = float(detector_confidence[9])
    right_hand_confidence = float(detector_confidence[10])

    for index, name in enumerate(names):
        confidence = person_confidence
        if name in coco:
            confidence = min(confidence, float(detector_confidence[coco[name]]))
        elif name == "root" or name.startswith("c_spine") or name == "c_neck":
            confidence = min(confidence, torso_confidence)
        elif name.startswith("l_") and any(
            part in name
            for part in ("wrist", "thumb", "index", "middle", "ring", "pinky")
        ):
            confidence = min(confidence, left_hand_confidence)
        elif name.startswith("r_") and any(
            part in name
            for part in ("wrist", "thumb", "index", "middle", "ring", "pinky")
        ):
            confidence = min(confidence, right_hand_confidence)
        result[index] = confidence
    return result


class MHRSkeletonAdapter:
    """Convert estimator tensors into a named teleoperation skeleton."""

    body_representation = "mhr"
    global_quaternion_semantics = "mhr_joint_frame_to_camera"
    local_quaternion_semantics = "joint_to_output_parent"
    estimator_output_type = "skeleton"

    def reset(self) -> None:
        """Reset adapter temporal state (the native adapter is stateless)."""

    def __init__(
        self,
        joint_names: Sequence[str],
        joint_parents: Sequence[int],
        joint_set: str | Sequence[str] = "teleop",
    ):
        self.native_joint_names = tuple(joint_names)
        self.native_joint_parents = np.asarray(joint_parents, dtype=np.int32)
        if len(self.native_joint_names) != len(self.native_joint_parents):
            raise ValueError("MHR joint names and parents have different lengths")

        if joint_set == "all":
            selected_names = self.native_joint_names
        elif joint_set == "teleop":
            selected_names = TELEOP_JOINT_NAMES
        elif isinstance(joint_set, str):
            raise ValueError(f"Unknown joint set: {joint_set}")
        else:
            selected_names = tuple(joint_set)

        name_to_index = {
            name: index for index, name in enumerate(self.native_joint_names)
        }
        missing = [name for name in selected_names if name not in name_to_index]
        if missing:
            raise ValueError(f"Joints missing from MHR model: {missing}")

        self.selected_indices = np.asarray(
            [name_to_index[name] for name in selected_names], dtype=np.int64
        )
        self.joint_names = tuple(selected_names)
        self.joint_set = joint_set if isinstance(joint_set, str) else "custom"
        self.joint_parents = _selected_parents(
            self.selected_indices, self.native_joint_parents
        )
        self.root_index = self.joint_names.index("root")

        # Estimator positions are already rotated into OpenCV camera axes. The
        # matrices map native MHR joint frames into the MHR world, so rotate
        # their world/output side only. Parent-relative rotations then cancel
        # this camera transform naturally.
        self._mhr_to_camera = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

    def convert(
        self,
        raw: Mapping[str, object],
        *,
        frame_id: int,
        source_timestamp_ns: int,
        submit_monotonic_ns: int,
        output_monotonic_ns: int,
        inference_ms: float,
        detection_ms: float | None = None,
        queue_ms: float | None = None,
        pose_ms: float | None = None,
    ) -> SkeletonFrame:
        positions_all = np.asarray(raw["joint_positions"], dtype=np.float32)
        rotations_all = np.asarray(raw["joint_global_rotations"], dtype=np.float32)
        expected = len(self.native_joint_names)
        if positions_all.shape != (expected, 3):
            raise ValueError(
                f"Expected joint positions {(expected, 3)}, got {positions_all.shape}"
            )
        if rotations_all.shape != (expected, 3, 3):
            raise ValueError(
                f"Expected joint rotations {(expected, 3, 3)}, got {rotations_all.shape}"
            )

        positions = np.ascontiguousarray(positions_all[self.selected_indices])
        global_matrices = rotations_all[self.selected_indices]
        basis = self._mhr_to_camera
        global_matrices = basis @ global_matrices

        local_matrices = np.empty_like(global_matrices)
        for index, parent in enumerate(self.joint_parents):
            if parent < 0:
                local_matrices[index] = global_matrices[index]
            else:
                local_matrices[index] = (
                    global_matrices[parent].T @ global_matrices[index]
                )

        global_quaternions = (
            Rotation.from_matrix(global_matrices).as_quat().astype(np.float32)
        )
        local_quaternions = (
            Rotation.from_matrix(local_matrices).as_quat().astype(np.float32)
        )
        person_confidence = float(raw.get("person_confidence", 0.0))
        detector_confidence_raw = raw.get("detector_keypoint_confidence")
        detector_confidence = (
            None
            if detector_confidence_raw is None
            else np.asarray(detector_confidence_raw, dtype=np.float32)
        )
        confidence = _joint_confidence(
            self.joint_names, person_confidence, detector_confidence
        )

        return SkeletonFrame(
            frame_id=frame_id,
            source_timestamp_ns=source_timestamp_ns,
            submit_monotonic_ns=submit_monotonic_ns,
            output_monotonic_ns=output_monotonic_ns,
            joint_names=self.joint_names,
            joint_parents=self.joint_parents.copy(),
            root_index=self.root_index,
            root_translation=positions[self.root_index].copy(),
            joint_positions=positions,
            local_joint_quaternions=np.ascontiguousarray(local_quaternions),
            global_joint_quaternions=np.ascontiguousarray(global_quaternions),
            joint_confidence=confidence,
            tracking_confidence=person_confidence,
            inference_ms=inference_ms,
            detection_ms=detection_ms,
            queue_ms=queue_ms,
            pose_ms=inference_ms if pose_ms is None else pose_ms,
        )
