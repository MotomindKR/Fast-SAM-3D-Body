from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import ValidationError
import pytest

from fastsam_client.config import ClientConfig, load_client_config


def _document(pipeline: str | None = None) -> str:
    graph = pipeline or (
        "videotestsrc ! tee name=t "
        "t. ! video/x-raw,format=RGB,width=64,height=48 ! "
        "appsink name=previewsink "
        "t. ! udpsink name=videosink host=127.0.0.1 port=5000"
    )
    return f"""
schema_version: 1
gstreamer:
  pipeline: >-
    {graph}
  preview_width: 64
  preview_height: 48
grpc:
  target: 127.0.0.1:50051
"""


def test_load_client_expands_environment_resolves_tls_and_hashes_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLIENT_SERVER", "example.test")
    raw = (
        _document().replace("127.0.0.1:50051", "${CLIENT_SERVER}:50051")
        + "  tls:\n    root_certificate: tls/ca.crt\n"
    ).encode()
    path = tmp_path / "client.yaml"
    path.write_bytes(raw)

    loaded = load_client_config(path)

    assert loaded.config.grpc.target == "example.test:50051"
    assert loaded.config.grpc.tls is not None
    assert (
        loaded.config.grpc.tls.root_certificate == (tmp_path / "tls/ca.crt").resolve()
    )
    assert loaded.sha256 == hashlib.sha256(raw).hexdigest()


def test_load_client_rejects_missing_environment_variable(tmp_path: Path) -> None:
    path = tmp_path / "client.yaml"
    path.write_text(_document().replace("127.0.0.1", "${MISSING_HOST}"))
    with pytest.raises(ValueError, match="MISSING_HOST"):
        load_client_config(path)


def test_client_schema_rejects_unknown_keys_and_invalid_target() -> None:
    base = {
        "gstreamer": {
            "pipeline": "videotestsrc ! appsink name=previewsink",
            "surprise": True,
        },
        "grpc": {"target": "not-an-address"},
    }
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ClientConfig.model_validate(base)

    del base["gstreamer"]["surprise"]
    with pytest.raises(ValidationError, match="HOST:PORT"):
        ClientConfig.model_validate(base)


def test_client_schema_requires_distinct_sink_names_and_ordered_backoff() -> None:
    base = {
        "gstreamer": {
            "pipeline": "videotestsrc ! appsink name=one",
            "preview_appsink_name": "one",
            "udp_sink_name": "one",
        }
    }
    with pytest.raises(ValidationError, match="must differ"):
        ClientConfig.model_validate(base)

    base["gstreamer"]["udp_sink_name"] = "two"
    base["grpc"] = {"reconnect_initial_s": 2, "reconnect_max_s": 1}
    with pytest.raises(ValidationError, match="reconnect_max_s"):
        ClientConfig.model_validate(base)
