from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import ValidationError
import pytest
import yaml

from fastsam_service.config import CameraConfig, ServiceConfig, load_service_config


def _document(pipeline: str = "videotestsrc ! appsink name=framesink") -> str:
    return f"""
schema_version: 1
gstreamer:
  pipeline: {pipeline}
camera:
  model: pinhole
  input_width: 64
  input_height: 48
  intrinsics:
    fx: 50
    fy: 51
    cx: 32
    cy: 24
  distortion: [0, 0, 0, 0, 0]
  rectification:
    output_width: 64
    output_height: 48
    balance: 0
"""


def test_load_expands_environment_resolves_paths_and_hashes_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_GST_SOURCE", "videotestsrc")
    raw = (
        _document("${TEST_GST_SOURCE} ! appsink name=framesink")
        + "inference:\n  repository_root: ./model-root\n"
        + "grpc:\n  tls:\n    certificate: tls/cert.pem\n"
        + "    private_key: tls/key.pem\n"
    ).encode()
    path = tmp_path / "service.yaml"
    path.write_bytes(raw)

    loaded = load_service_config(path)

    assert loaded.config.gstreamer.pipeline.startswith("videotestsrc")
    assert (
        loaded.config.inference.repository_root == (tmp_path / "model-root").resolve()
    )
    assert loaded.config.grpc.tls is not None
    assert loaded.config.grpc.tls.certificate == (tmp_path / "tls/cert.pem").resolve()
    assert loaded.sha256 == hashlib.sha256(raw).hexdigest()


def test_load_rejects_missing_environment_variable(tmp_path: Path) -> None:
    path = tmp_path / "service.yaml"
    path.write_text(_document("${DOES_NOT_EXIST} ! appsink name=framesink"))
    with pytest.raises(ValueError, match="DOES_NOT_EXIST"):
        load_service_config(path)


def test_schema_rejects_unknown_keys() -> None:
    document = ServiceConfig.model_validate
    with pytest.raises(ValidationError, match="extra_forbidden"):
        document(
            {
                "gstreamer": {
                    "pipeline": "videotestsrc ! appsink name=framesink",
                    "surprise": True,
                },
                "camera": {
                    "model": "pinhole",
                    "input_width": 64,
                    "input_height": 48,
                    "intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24},
                    "distortion": [0, 0, 0, 0],
                    "rectification": {
                        "output_width": 64,
                        "output_height": 48,
                        "balance": 0,
                    },
                },
            }
        )


def test_service_accepts_body_only_inference() -> None:
    document = yaml.safe_load(_document())
    document["inference"] = {"inference_mode": "body"}

    config = ServiceConfig.model_validate(document)

    assert config.inference.inference_mode == "body"
    assert config.inference.to_teleop_config().inference_mode == "body"


@pytest.mark.parametrize(
    ("model", "distortion", "valid"),
    [
        ("pinhole", [0] * 4, True),
        ("pinhole", [0] * 5, True),
        ("pinhole", [0] * 8, True),
        ("pinhole", [0] * 6, False),
        ("opencv_fisheye", [0] * 4, True),
        ("opencv_fisheye", [0] * 5, False),
    ],
)
def test_distortion_lengths(model: str, distortion: list[int], valid: bool) -> None:
    values = {
        "model": model,
        "input_width": 64,
        "input_height": 48,
        "intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24},
        "distortion": distortion,
        "rectification": {
            "output_width": 64,
            "output_height": 48,
            "balance": 0,
        },
    }
    if valid:
        CameraConfig.model_validate(values)
    else:
        with pytest.raises(ValidationError, match="distortion requires"):
            CameraConfig.model_validate(values)
