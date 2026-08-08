from __future__ import annotations

import json

import pytest

from sam_3d_body.utils.tensorrt_manifest import (
    load_engine_manifest,
    manifest_path,
    validate_backbone_manifest,
)


def _manifest(engine_size: int) -> dict[str, object]:
    shapes = {
        "min": [3, 3, 384, 384],
        "opt": [3, 3, 384, 384],
        "max": [3, 3, 384, 384],
    }
    output_shapes = {
        "min": [3, 1280, 24, 24],
        "opt": [3, 1280, 24, 24],
        "max": [3, 1280, 24, 24],
    }
    return {
        "schema_version": 1,
        "artifact_type": "dinov3_backbone_tensorrt",
        "engine_size_bytes": engine_size,
        "profiles": [
            {
                "index": 0,
                "inputs": {"input": shapes},
                "outputs": {"output": output_shapes},
            }
        ],
    }


def test_backbone_manifest_validates_shapes_and_size(tmp_path):
    engine = tmp_path / "backbone.engine"
    engine.write_bytes(b"engine")
    manifest = _manifest(engine.stat().st_size)

    validate_backbone_manifest(
        engine,
        manifest,
        image_size=(384, 384),
        embed_dim=1280,
        output_size=(24, 24),
    )

    with pytest.raises(RuntimeError, match="configured shape"):
        validate_backbone_manifest(
            engine,
            manifest,
            image_size=(448, 448),
            embed_dim=1280,
            output_size=(28, 28),
        )

    manifest["engine_size_bytes"] = engine.stat().st_size + 1
    with pytest.raises(RuntimeError, match="engine size"):
        validate_backbone_manifest(
            engine,
            manifest,
            image_size=(384, 384),
            embed_dim=1280,
            output_size=(24, 24),
        )


def test_manifest_loader_rejects_unknown_schema(tmp_path):
    engine = tmp_path / "backbone.engine"
    engine.write_bytes(b"engine")
    path = manifest_path(engine)
    path.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Unsupported TensorRT manifest schema"):
        load_engine_manifest(engine)
