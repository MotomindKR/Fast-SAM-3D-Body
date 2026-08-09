from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

_ENVIRONMENT_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )


def _validate_host_port(value: str, *, field_name: str) -> str:
    if value.startswith("["):
        closing = value.rfind("]:")
        if closing <= 1:
            raise ValueError(f"{field_name} must be HOST:PORT or [IPv6]:PORT")
        port_text = value[closing + 2 :]
    else:
        host, separator, port_text = value.rpartition(":")
        if not separator or not host or ":" in host:
            raise ValueError(f"{field_name} must be HOST:PORT or [IPv6]:PORT")
    try:
        port = int(port_text)
    except ValueError as error:
        raise ValueError(f"{field_name} port must be an integer") from error
    if not 1 <= port <= 65535:
        raise ValueError(f"{field_name} port must be in [1, 65535]")
    return value


class ClientGStreamerConfig(_StrictModel):
    """One sender graph containing the local preview and UDP sink branches."""

    pipeline: str = Field(min_length=1)
    preview_appsink_name: str = Field(
        default="previewsink", pattern=r"^[A-Za-z0-9_-]+$"
    )
    udp_sink_name: str = Field(default="videosink", pattern=r"^[A-Za-z0-9_-]+$")
    preview_width: int = Field(default=640, gt=0, le=8192)
    preview_height: int = Field(default=360, gt=0, le=8192)
    startup_timeout_s: float = Field(default=10.0, gt=0.0, le=120.0)
    pull_timeout_ms: int = Field(default=500, ge=10, le=60_000)

    @model_validator(mode="after")
    def _different_sink_names(self) -> "ClientGStreamerConfig":
        if self.preview_appsink_name == self.udp_sink_name:
            raise ValueError("preview_appsink_name and udp_sink_name must differ")
        return self


class ClientTLSConfig(_StrictModel):
    root_certificate: Path
    server_name_override: str | None = Field(default=None, min_length=1)


class ClientGrpcConfig(_StrictModel):
    target: str = Field(default="127.0.0.1:50051", min_length=3)
    tls: ClientTLSConfig | None = None
    connect_timeout_s: float = Field(default=10.0, gt=0.0, le=120.0)
    rpc_timeout_s: float = Field(default=5.0, gt=0.0, le=120.0)
    reconnect_initial_s: float = Field(default=0.25, gt=0.0, le=60.0)
    reconnect_max_s: float = Field(default=5.0, gt=0.0, le=300.0)

    @field_validator("target")
    @classmethod
    def _valid_target(cls, value: str) -> str:
        return _validate_host_port(value, field_name="target")

    @model_validator(mode="after")
    def _valid_reconnect_range(self) -> "ClientGrpcConfig":
        if self.reconnect_max_s < self.reconnect_initial_s:
            raise ValueError("reconnect_max_s must be at least reconnect_initial_s")
        return self


class DisplayConfig(_StrictModel):
    title: str = Field(default="Fast SAM 3D Body Teleoperation", min_length=1)
    refresh_hz: float = Field(default=60.0, gt=0.0, le=240.0)
    confidence_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    root_centered: bool = True
    axis_span_m: float = Field(default=2.5, gt=0.0, le=100.0)
    mirror_preview: bool = False
    show_grid: bool = True

    @field_validator("axis_span_m")
    @classmethod
    def _finite_axis_span(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("axis_span_m must be finite")
        return value


class ClientRuntimeConfig(_StrictModel):
    stats_interval_s: float = Field(default=2.0, gt=0.0, le=3600.0)
    shutdown_timeout_s: float = Field(default=3.0, gt=0.0, le=60.0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ClientConfig(_StrictModel):
    schema_version: Literal[1] = 1
    gstreamer: ClientGStreamerConfig
    grpc: ClientGrpcConfig = ClientGrpcConfig()
    display: DisplayConfig = DisplayConfig()
    runtime: ClientRuntimeConfig = ClientRuntimeConfig()


@dataclass(frozen=True, slots=True)
class LoadedClientConfig:
    config: ClientConfig
    path: Path
    sha256: str


def _expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        missing: set[str] = set()

        def substitute(match: re.Match[str]) -> str:
            name = match.group(1)
            expanded = os.environ.get(name)
            if expanded is None:
                missing.add(name)
                return match.group(0)
            return expanded

        result = _ENVIRONMENT_VARIABLE.sub(substitute, value)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"Undefined environment variable(s): {names}")
        return result
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    return value


def _absolute_path(value: object, base_directory: Path) -> str:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base_directory / path
    return str(path.resolve())


def load_client_config(path: str | Path) -> LoadedClientConfig:
    """Load strict YAML, expand environment variables, and resolve TLS paths."""

    config_path = Path(path).expanduser().resolve()
    raw = config_path.read_bytes()
    document = yaml.safe_load(raw)
    if not isinstance(document, dict):
        raise ValueError("Client configuration must be a YAML mapping")
    expanded = _expand_environment(document)
    assert isinstance(expanded, dict)
    grpc_config = expanded.get("grpc")
    tls = grpc_config.get("tls") if isinstance(grpc_config, dict) else None
    if isinstance(tls, dict) and tls.get("root_certificate") is not None:
        tls["root_certificate"] = _absolute_path(
            tls["root_certificate"], config_path.parent
        )
    config = ClientConfig.model_validate(expanded)
    return LoadedClientConfig(
        config=config,
        path=config_path,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def validate_declared_files(config: ClientConfig) -> None:
    if config.grpc.tls is None:
        return
    certificate = config.grpc.tls.root_certificate
    if not certificate.is_file():
        raise FileNotFoundError(f"Missing gRPC root certificate: {certificate}")
