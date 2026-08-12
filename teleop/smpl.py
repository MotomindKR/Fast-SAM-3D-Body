from __future__ import annotations

from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from mhr2smpl.multi_view import MinimalMultiViewNet, rot6d_to_rotmat, split_output

from .skeleton import _joint_confidence
from .types import SkeletonFrame

SMPLX_BODY_JOINT_NAMES = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

SMPLX_BODY_JOINT_PARENTS = np.asarray(
    (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19),
    dtype=np.int32,
)

# Match each standardized output joint to the nearest native MHR joint for
# detector-confidence propagation and absolute pelvis placement.
_SMPLX_TO_MHR = {
    "pelvis": "root",
    "left_hip": "l_upleg",
    "right_hip": "r_upleg",
    "spine1": "c_spine0",
    "left_knee": "l_lowleg",
    "right_knee": "r_lowleg",
    "spine2": "c_spine1",
    "left_ankle": "l_foot",
    "right_ankle": "r_foot",
    "spine3": "c_spine2",
    "left_foot": "l_talocrural",
    "right_foot": "r_talocrural",
    "neck": "c_neck",
    "left_collar": "l_clavicle",
    "right_collar": "r_clavicle",
    "head": "c_head",
    "left_shoulder": "l_uparm",
    "right_shoulder": "r_uparm",
    "left_elbow": "l_lowarm",
    "right_elbow": "r_lowarm",
    "left_wrist": "l_wrist",
    "right_wrist": "r_wrist",
}


def _axis_angle_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """Vectorized Rodrigues conversion with stable small-angle coefficients."""

    if rotvec.shape[-1] != 3:
        raise ValueError(f"Expected axis-angle (...,3), got {tuple(rotvec.shape)}")
    angle2 = torch.sum(rotvec * rotvec, dim=-1, keepdim=True)
    angle = torch.sqrt(angle2)
    small = angle2 < 1e-8
    a = torch.where(
        small,
        1.0 - angle2 / 6.0 + angle2 * angle2 / 120.0,
        torch.sin(angle) / angle.clamp_min(1e-8),
    )
    b = torch.where(
        small,
        0.5 - angle2 / 24.0 + angle2 * angle2 / 720.0,
        (1.0 - torch.cos(angle)) / angle2.clamp_min(1e-8),
    )
    x, y, z = rotvec.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(
        rotvec.shape[:-1] + (3, 3)
    )
    identity = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    identity = identity.expand(rotvec.shape[:-1] + (3, 3))
    return identity + a[..., None] * skew + b[..., None] * (skew @ skew)


class MHR2SMPLXBodyAdapter:
    """Convert one native MHR mesh into the standard SMPL-X body hierarchy.

    The learned network predicts SMPL-compatible root/body pose and shape. A
    small FK implementation evaluates only the first 22 SMPL-X joints; it does
    not construct a body mesh or require the ``smplx`` Python package.
    """

    body_representation = "smplx_body_22"
    joint_set = "body"
    global_quaternion_semantics = "smplx_joint_frame_to_camera"
    local_quaternion_semantics = "joint_to_smplx_parent"
    estimator_output_type = "smpl"

    def __init__(
        self,
        native_joint_names: Sequence[str],
        *,
        converter_model_path: str | Path,
        mapping_path: str | Path,
        sample_indices_path: str | Path,
        smplx_model_path: str | Path,
        device: str | torch.device | None = None,
    ) -> None:
        self.joint_names = SMPLX_BODY_JOINT_NAMES
        self.joint_parents = SMPLX_BODY_JOINT_PARENTS.copy()
        self.root_index = 0
        self.native_joint_names = tuple(native_joint_names)
        try:
            self._mhr_root_index = self.native_joint_names.index("root")
        except ValueError as error:
            raise ValueError("MHR model has no root joint") from error

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        converter_model_path = Path(converter_model_path)
        mapping_path = Path(mapping_path)
        sample_indices_path = Path(sample_indices_path)
        smplx_model_path = Path(smplx_model_path)
        for label, path in (
            ("MHR-to-SMPL converter", converter_model_path),
            ("MHR-to-SMPL mapping", mapping_path),
            ("SMPL vertex sample indices", sample_indices_path),
            ("neutral SMPL-X model", smplx_model_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {label}: {path}")

        mapping = np.load(mapping_path)
        if "mhr_vert_ids" not in mapping:
            raise ValueError(
                f"{mapping_path} has no mhr_vert_ids; run "
                "tools/prepare_mhr2smpl_assets.py"
            )
        sample_indices = np.load(sample_indices_path).astype(np.int64)
        mhr_vert_ids = mapping["mhr_vert_ids"].astype(np.int64)[sample_indices]
        barycentric = mapping["baryc_coords"].astype(np.float32)[sample_indices]
        self._mhr_vert_ids = torch.as_tensor(
            mhr_vert_ids, dtype=torch.long, device=self.device
        )
        self._barycentric = torch.as_tensor(
            barycentric, dtype=torch.float32, device=self.device
        )
        self._axis_flip = torch.tensor(
            (1.0, -1.0, -1.0), dtype=torch.float32, device=self.device
        )

        self._network = MinimalMultiViewNet(input_dim=sample_indices.size * 3).to(
            self.device
        )
        state = torch.load(
            converter_model_path, map_location=self.device, weights_only=True
        )
        self._network.load_state_dict(state)
        self._network.eval()

        body = np.load(smplx_model_path, allow_pickle=True)
        template = np.asarray(body["v_template"], dtype=np.float32)
        shape_dirs = np.asarray(body["shapedirs"][:, :, :10], dtype=np.float32)
        regressor = np.asarray(
            body["J_regressor"][: len(self.joint_names)], dtype=np.float32
        )
        parents = np.asarray(
            body["kintree_table"][0, : len(self.joint_names)], dtype=np.int64
        )
        parents[0] = -1
        if not np.array_equal(parents.astype(np.int32), self.joint_parents):
            raise ValueError("SMPL-X model has an unexpected body-joint hierarchy")
        rest_joints = regressor @ template
        joint_shape_dirs = np.einsum(
            "jv,vcn->jcn", regressor, shape_dirs, optimize=True
        )
        self._rest_joints = torch.as_tensor(
            rest_joints, dtype=torch.float32, device=self.device
        )
        self._joint_shape_dirs = torch.as_tensor(
            joint_shape_dirs, dtype=torch.float32, device=self.device
        )
        self._model_to_camera = torch.diag(
            torch.tensor((1.0, -1.0, -1.0), device=self.device)
        )

    def reset(self) -> None:
        """Reset converter temporal state (currently stateless)."""

    def _infer_body(
        self, pred_vertices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vertices = pred_vertices.to(device=self.device, dtype=torch.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(
                f"Expected MHR vertices (N,3), got {tuple(vertices.shape)}"
            )

        # The learned converter was trained in the MHR native coordinate frame.
        # Translation cancels during centroid normalization, so it is omitted.
        vertices = vertices * self._axis_flip
        triangles = vertices[self._mhr_vert_ids]
        sampled = torch.sum(triangles * self._barycentric[..., None], dim=1)
        sampled = sampled - sampled.mean(dim=0, keepdim=True)

        with torch.inference_mode():
            params = self._network.forward_single_view(sampled.reshape(1, -1))
            root_6d, body_pose, betas = split_output(params)
            root_rotation = rot6d_to_rotmat(root_6d)[0]
            local_body_rotations = _axis_angle_to_matrix(body_pose.reshape(-1, 3))
        return root_rotation, local_body_rotations, betas[0]

    def _forward_kinematics(
        self,
        root_rotation: torch.Tensor,
        local_body_rotations: torch.Tensor,
        betas: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rest = self._rest_joints + torch.einsum(
            "jcn,n->jc", self._joint_shape_dirs, betas
        )
        local_rotations = torch.cat((root_rotation[None], local_body_rotations), dim=0)
        global_rotations = [local_rotations[0]]
        positions = [torch.zeros(3, dtype=torch.float32, device=self.device)]
        for index in range(1, len(self.joint_names)):
            parent = int(self.joint_parents[index])
            global_rotations.append(global_rotations[parent] @ local_rotations[index])
            offset = rest[index] - rest[parent]
            positions.append(positions[parent] + global_rotations[parent] @ offset)
        model_positions = torch.stack(positions)
        model_global_rotations = torch.stack(global_rotations)
        camera_positions = model_positions @ self._model_to_camera.T
        camera_global_rotations = self._model_to_camera @ model_global_rotations
        camera_local_rotations = local_rotations.clone()
        camera_local_rotations[0] = self._model_to_camera @ local_rotations[0]
        return camera_positions, camera_global_rotations, camera_local_rotations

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
        conversion_start_ns = time.perf_counter_ns()
        vertices = torch.as_tensor(raw["pred_vertices"], device=self.device)
        joint_positions = torch.as_tensor(raw["joint_positions"], device=self.device)
        if joint_positions.shape != (len(self.native_joint_names), 3):
            raise ValueError(
                "Unexpected native MHR joint position shape: "
                f"{tuple(joint_positions.shape)}"
            )

        root_rotation, body_rotations, betas = self._infer_body(vertices)
        positions, global_matrices, local_matrices = self._forward_kinematics(
            root_rotation, body_rotations, betas
        )
        root_translation = joint_positions[self._mhr_root_index]
        positions = positions + root_translation[None]

        positions_np, global_np, local_np = (
            value.detach().cpu().numpy()
            for value in (positions, global_matrices, local_matrices)
        )
        global_quaternions = (
            Rotation.from_matrix(global_np).as_quat().astype(np.float32)
        )
        local_quaternions = Rotation.from_matrix(local_np).as_quat().astype(np.float32)
        person_confidence = float(raw.get("person_confidence", 0.0))
        detector_raw = raw.get("detector_keypoint_confidence")
        detector_confidence = (
            None if detector_raw is None else np.asarray(detector_raw, dtype=np.float32)
        )
        native_confidence = _joint_confidence(
            self.native_joint_names, person_confidence, detector_confidence
        )
        native_lookup = {
            name: index for index, name in enumerate(self.native_joint_names)
        }
        confidence = np.asarray(
            [
                native_confidence[native_lookup[_SMPLX_TO_MHR[name]]]
                for name in self.joint_names
            ],
            dtype=np.float32,
        )
        conversion_ms = (time.perf_counter_ns() - conversion_start_ns) / 1e6

        return SkeletonFrame(
            frame_id=frame_id,
            source_timestamp_ns=source_timestamp_ns,
            submit_monotonic_ns=submit_monotonic_ns,
            output_monotonic_ns=output_monotonic_ns,
            joint_names=self.joint_names,
            joint_parents=self.joint_parents.copy(),
            root_index=self.root_index,
            root_translation=np.ascontiguousarray(positions_np[0], dtype=np.float32),
            joint_positions=np.ascontiguousarray(positions_np, dtype=np.float32),
            local_joint_quaternions=np.ascontiguousarray(local_quaternions),
            global_joint_quaternions=np.ascontiguousarray(global_quaternions),
            joint_confidence=confidence,
            tracking_confidence=person_confidence,
            inference_ms=inference_ms,
            detection_ms=detection_ms,
            queue_ms=queue_ms,
            pose_ms=inference_ms if pose_ms is None else pose_ms,
            conversion_ms=conversion_ms,
            body_representation=self.body_representation,
            global_quaternion_semantics=self.global_quaternion_semantics,
            local_quaternion_semantics=self.local_quaternion_semantics,
        )
