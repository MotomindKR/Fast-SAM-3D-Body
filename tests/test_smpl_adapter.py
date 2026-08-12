from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from teleop.smpl import MHR2SMPLXBodyAdapter, _SMPLX_TO_MHR


def _fake_smplx_model(path: Path) -> None:
    joint_count = 22
    template = np.zeros((joint_count, 3), dtype=np.float32)
    parents = np.asarray(
        (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19),
        dtype=np.int64,
    )
    for index in range(1, joint_count):
        template[index] = template[parents[index]] + (0.0, 0.1, 0.0)
    regressor = np.eye(joint_count, dtype=np.float32)
    shapedirs = np.zeros((joint_count, 3, 10), dtype=np.float32)
    kintree = np.stack((parents, np.arange(joint_count, dtype=np.int64)))
    np.savez(
        path,
        v_template=template,
        shapedirs=shapedirs,
        J_regressor=regressor,
        kintree_table=kintree,
    )


def test_learned_adapter_emits_standard_smplx_body_hierarchy(tmp_path: Path) -> None:
    model_path = tmp_path / "SMPLX_NEUTRAL.npz"
    _fake_smplx_model(model_path)
    native_names = tuple(dict.fromkeys(_SMPLX_TO_MHR.values()))
    adapter = MHR2SMPLXBodyAdapter(
        native_names,
        converter_model_path=(
            "mhr2smpl/experiments/multiview_n30000_e500/best_model.pth"
        ),
        mapping_path="mhr2smpl/data/mhr2smpl_mapping.npz",
        sample_indices_path=(
            "mhr2smpl/experiments/multiview_n30000_e500/sample_idx.npy"
        ),
        smplx_model_path=model_path,
        device="cpu",
    )
    native_positions = np.zeros((len(native_names), 3), dtype=np.float32)
    native_positions[native_names.index("root")] = (1.0, 2.0, 3.0)
    frame = adapter.convert(
        {
            "pred_vertices": np.zeros((18439, 3), dtype=np.float32),
            "joint_positions": native_positions,
            "person_confidence": 0.9,
        },
        frame_id=4,
        source_timestamp_ns=10,
        submit_monotonic_ns=20,
        output_monotonic_ns=30,
        inference_ms=5.0,
    )

    assert frame.body_representation == "smplx_body_22"
    assert frame.joint_names[0] == "pelvis"
    assert frame.joint_names[-1] == "right_wrist"
    assert frame.joint_positions.shape == (22, 3)
    assert frame.joint_parents.tolist() == adapter.joint_parents.tolist()
    assert frame.root_translation == pytest.approx([1.0, 2.0, 3.0])
    assert np.linalg.norm(frame.local_joint_quaternions, axis=1) == pytest.approx(
        np.ones(22), abs=1e-5
    )
    assert frame.conversion_ms is not None and frame.conversion_ms > 0.0
