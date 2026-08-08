from __future__ import annotations

import argparse

import pytest

from benchmark_skeleton_teleop import _csv_ints, _validate_args, build_parser
from run_skeleton_teleop import image_size_argument, json_compatible


def test_benchmark_matrix_arguments_are_parsed():
    args = build_parser().parse_args(
        [
            "--source",
            "video.avi",
            "--intrinsics",
            "camera.json",
            "--image-sizes",
            "384,448,512,576",
            "--batch-sizes",
            "1,3",
            "--detection-modes",
            "inline,prefetch",
        ]
    )
    _validate_args(args)

    assert args.image_sizes == [384, 448, 512, 576]
    assert args.batch_sizes == [1, 3]
    assert args.detection_modes == ["inline", "prefetch"]


def test_benchmark_rejects_unsupported_batch_size():
    args = build_parser().parse_args(
        [
            "--source",
            "video.avi",
            "--intrinsics",
            "camera.json",
            "--batch-sizes",
            "5",
        ]
    )
    with pytest.raises(ValueError, match="Unsupported batch sizes"):
        _validate_args(args)


def test_json_compatible_replaces_nonfinite_metrics():
    assert json_compatible({"ok": 1.0, "missing": float("nan")}) == {
        "ok": 1.0,
        "missing": None,
    }


def test_csv_ints_requires_values():
    with pytest.raises(argparse.ArgumentTypeError, match="at least one"):
        _csv_ints(",,")


@pytest.mark.parametrize("value", ["0", "400", "416", "nope"])
def test_image_size_requires_supported_full_model_alignment(value):
    with pytest.raises(argparse.ArgumentTypeError):
        image_size_argument(value)
