from __future__ import annotations

import os

import pytest
import torch

from run_skeleton_teleop import build_parser
from teleop.runtime import (
    TeleopConfig,
    configure_profile,
    default_backbone_engine,
    default_batched_backbone_engine,
    resolve_runtime_paths,
)
from sam_3d_body.data.utils.gpu_batch import _stacked_pixel_grid, prepare_batch_gpu
from sam_3d_body.models.backbones.dinov3_tensorrt import TRTDinov3Backbone
from sam_3d_body.utils.cuda_graph import FixedShapeCudaGraph


def test_stacked_pixel_grid_is_cached_and_xy_ordered():
    first = _stacked_pixel_grid(torch.device("cpu"), 2, 3)
    second = _stacked_pixel_grid(torch.device("cpu"), 2, 3)

    assert first.data_ptr() == second.data_ptr()
    torch.testing.assert_close(
        first,
        torch.tensor(
            [
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
                [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
            ]
        ),
    )


def test_profile_selects_engine_by_spatial_size(tmp_path, monkeypatch):
    environment = os.environ.copy()
    environment.pop("TRT_BACKBONE_PATH", None)
    monkeypatch.setattr(os, "environ", environment)
    configure_profile("balanced", 448, str(tmp_path / "missing.engine"))

    assert default_backbone_engine(512).endswith("backbone_dinov3_fp16.engine")
    assert default_backbone_engine(448).endswith("backbone_dinov3_448_fp16.engine")
    assert default_batched_backbone_engine(512).endswith(
        "backbone_dinov3_batched_fp16.engine"
    )
    assert environment["DECODER_CUDA_GRAPH"] == "1"
    assert environment["USE_TRT_BACKBONE"] == "0"
    assert "TRT_BACKBONE_PATH" not in environment


def test_runtime_paths_do_not_depend_on_consumer_working_directory(
    tmp_path, monkeypatch
):
    repository = tmp_path / "model-repository"
    monkeypatch.chdir(tmp_path)
    paths = resolve_runtime_paths(TeleopConfig(repository_root=repository))

    assert paths.repository_root == repository
    assert paths.model_checkpoint == (
        repository / "checkpoints/sam-3d-body-dinov3/model.ckpt"
    )
    assert paths.yolo_model == repository / "checkpoints/yolo/yolo11m-pose.engine"


def test_body_only_temporal_batches_use_flexible_body_crop_engine(tmp_path):
    paths = resolve_runtime_paths(
        TeleopConfig(
            repository_root=tmp_path,
            inference_mode="body",
            temporal_batch_size=4,
        )
    )

    assert paths.backbone_engine.name == "backbone_dinov3_fp16.engine"


def test_runtime_rejects_unknown_inference_mode():
    with pytest.raises(ValueError, match="inference_mode"):
        TeleopConfig(inference_mode="hands")


def test_target_tracking_cli_defaults_and_validation():
    parser = build_parser()
    defaults = parser.parse_args(["--intrinsics", "camera.json"])
    assert defaults.person_selection == "strict"
    assert defaults.inference_mode == "full"
    assert defaults.target_init == "center"
    assert not hasattr(defaults, "address")
    assert not hasattr(defaults, "topic")
    assert not hasattr(defaults, "no_output")

    tracking = parser.parse_args(
        [
            "--intrinsics",
            "camera.json",
            "--person-selection",
            "track",
            "--target-max-gap-ms",
            "500",
        ]
    )
    assert tracking.person_selection == "track"
    assert tracking.target_max_gap_ms == 500.0
    body = parser.parse_args(
        ["--intrinsics", "camera.json", "--inference-mode", "body"]
    )
    assert body.inference_mode == "body"
    with pytest.raises(SystemExit):
        parser.parse_args(["--intrinsics", "camera.json", "--target-max-cost", "1.1"])


def test_tensorrt_profile_selection_prefers_exact_optimum():
    backbone = object.__new__(TRTDinov3Backbone)
    backbone._profile_shapes = [
        ((3, 3, 512, 512), (3, 3, 512, 512), (3, 3, 512, 512)),
        ((3, 3, 512, 512), (6, 3, 512, 512), (12, 3, 512, 512)),
        ((12, 3, 512, 512), (12, 3, 512, 512), (12, 3, 512, 512)),
    ]

    assert backbone._select_profile((3, 3, 512, 512)) == 0
    assert backbone._select_profile((6, 3, 512, 512)) == 1
    assert backbone._select_profile((12, 3, 512, 512)) == 2
    with pytest.raises(RuntimeError, match="No TensorRT optimization profile"):
        backbone._select_profile((15, 3, 512, 512))


def test_gpu_batch_preparation_pairs_each_image_with_its_box():
    images = torch.stack(
        [
            torch.zeros(3, 4, 4, dtype=torch.uint8),
            torch.full((3, 4, 4), 255, dtype=torch.uint8),
        ]
    )
    boxes = torch.tensor([[0, 0, 4, 4], [0, 0, 4, 4]], dtype=torch.float32)
    batch = prepare_batch_gpu(
        images,
        boxes,
        torch.eye(3).unsqueeze(0),
        output_size=(2, 2),
        padding=1.0,
        device="cpu",
    )
    second_only = prepare_batch_gpu(
        images[1],
        boxes[1:2],
        torch.eye(3).unsqueeze(0),
        output_size=(2, 2),
        padding=1.0,
        device="cpu",
    )

    assert batch["_full_image_gpu"].shape == (2, 3, 4, 4)
    torch.testing.assert_close(batch["img"][0, 0], torch.zeros(3, 2, 2))
    torch.testing.assert_close(batch["img"][0, 1], second_only["img"][0, 0])
    assert batch["img"][0, 1].mean() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fixed_shape_cuda_graph_replays_new_inputs():
    inputs = (torch.tensor([1.0, 2.0], device="cuda"),)
    batch = {"scale": torch.tensor([2.0], device="cuda")}
    graph = FixedShapeCudaGraph(
        lambda static_inputs, static_batch: (static_inputs[0] * static_batch["scale"]),
        inputs,
        batch,
        batch_keys=("scale",),
        warmup_iterations=1,
    )

    output = graph.replay(
        (torch.tensor([3.0, 4.0], device="cuda"),),
        {"scale": torch.tensor([5.0], device="cuda")},
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(output, torch.tensor([15.0, 20.0], device="cuda"))
