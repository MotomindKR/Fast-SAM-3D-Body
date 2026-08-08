from __future__ import annotations

import os

import pytest
import torch

from run_skeleton_teleop import configure_profile, default_backbone_engine
from sam_3d_body.data.utils.gpu_batch import _stacked_pixel_grid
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
    assert environment["DECODER_CUDA_GRAPH"] == "1"
    assert environment["USE_TRT_BACKBONE"] == "0"
    assert "TRT_BACKBONE_PATH" not in environment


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
