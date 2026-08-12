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

from teleop import TeleopConfig

_ENVIRONMENT_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ASSET_PATH_FIELDS = (
    "repository_root",
    "model_checkpoint",
    "mhr_model",
    "yolo_model",
    "backbone_engine",
    "smpl_converter_model",
    "smpl_mapping",
    "smpl_sample_indices",
    "smplx_model",
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )


class GStreamerConfig(_StrictModel):
    pipeline: str = Field(min_length=1)
    appsink_name: str = Field(default="framesink", pattern=r"^[A-Za-z0-9_-]+$")
    startup_timeout_s: float = Field(default=10.0, gt=0.0, le=120.0)
    pull_timeout_ms: int = Field(default=1000, ge=10, le=60_000)


class CameraIntrinsicsConfig(_StrictModel):
    fx: float = Field(gt=0.0)
    fy: float = Field(gt=0.0)
    cx: float
    cy: float

    def matrix(self) -> list[list[float]]:
        return [
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ]


class RectificationConfig(_StrictModel):
    output_width: int = Field(gt=0)
    output_height: int = Field(gt=0)
    balance: float = Field(ge=0.0, le=1.0)


class CameraConfig(_StrictModel):
    model: Literal["pinhole", "opencv_fisheye"]
    input_width: int = Field(gt=0)
    input_height: int = Field(gt=0)
    intrinsics: CameraIntrinsicsConfig
    distortion: tuple[float, ...]
    rectification: RectificationConfig

    @field_validator("distortion")
    @classmethod
    def _valid_distortion(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not all(math.isfinite(coefficient) for coefficient in value):
            raise ValueError("distortion coefficients must be finite")
        return value

    @model_validator(mode="after")
    def _valid_distortion_length(self) -> "CameraConfig":
        expected = (4, 5, 8) if self.model == "pinhole" else (4,)
        if len(self.distortion) not in expected:
            lengths = ", ".join(str(length) for length in expected)
            raise ValueError(
                f"{self.model} distortion requires {lengths} coefficients; "
                f"got {len(self.distortion)}"
            )
        return self


class InferenceConfig(_StrictModel):
    profile: Literal["quality", "balanced", "fast"] = "balanced"
    image_size: int = Field(default=512, gt=0, multiple_of=64)
    repository_root: Path | None = None
    model_checkpoint: Path = Path("checkpoints/sam-3d-body-dinov3/model.ckpt")
    mhr_model: Path = Path("checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt")
    yolo_model: Path = Path("checkpoints/yolo/yolo11m-pose.engine")
    backbone_engine: Path | None = None
    inference_mode: Literal["full", "body"] = "full"
    output_representation: Literal["mhr", "smplx_body_22"] = "smplx_body_22"
    joint_set: Literal["teleop", "all"] = "teleop"
    smpl_converter_model: Path = Path(
        "mhr2smpl/experiments/multiview_n30000_e500/best_model.pth"
    )
    smpl_mapping: Path = Path("mhr2smpl/data/mhr2smpl_mapping.npz")
    smpl_sample_indices: Path = Path(
        "mhr2smpl/experiments/multiview_n30000_e500/sample_idx.npy"
    )
    smplx_model: Path = Path("mhr2smpl/data/SMPLX_NEUTRAL.npz")
    smoothing_time_constant_ms: float = Field(default=35.0, ge=0.0)
    bbox_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    temporal_batch_size: Literal[1, 2, 3, 4] = 1
    prefetch_detections: bool = True
    person_selection: Literal["strict", "track"] = "track"
    target_init_strategy: Literal["center", "largest", "confidence"] = "center"
    target_max_gap_ms: float = Field(default=750.0, gt=0.0)
    target_max_association_cost: float = Field(default=0.65, gt=0.0, le=1.0)
    target_min_association_margin: float = Field(default=0.08, ge=0.0, le=1.0)

    def to_teleop_config(self) -> TeleopConfig:
        return TeleopConfig(**self.model_dump())


class GrpcTLSConfig(_StrictModel):
    certificate: Path
    private_key: Path


class GrpcConfig(_StrictModel):
    listen: str = Field(default="127.0.0.1:50051", min_length=3)
    max_clients: int = Field(default=8, ge=1, le=1024)
    tls: GrpcTLSConfig | None = None

    @field_validator("listen")
    @classmethod
    def _valid_listen_address(cls, value: str) -> str:
        if value.startswith("["):
            closing = value.rfind("]:")
            if closing <= 1:
                raise ValueError("listen must be HOST:PORT or [IPv6]:PORT")
            host = value[1:closing]
            port_text = value[closing + 2 :] if closing >= 0 else ""
        else:
            host, separator, port_text = value.rpartition(":")
            if not separator or not host or ":" in host:
                raise ValueError("listen must be HOST:PORT or [IPv6]:PORT")
        try:
            port = int(port_text)
        except ValueError as error:
            raise ValueError("listen port must be an integer") from error
        if not 1 <= port <= 65535:
            raise ValueError("listen port must be in [1, 65535]")
        return value


class RuntimeConfig(_StrictModel):
    warmup_iterations: int = Field(default=4, ge=0, le=32)
    stats_interval_s: float = Field(default=2.0, gt=0.0, le=3600.0)
    shutdown_grace_s: float = Field(default=2.0, ge=0.0, le=60.0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ServiceConfig(_StrictModel):
    schema_version: Literal[1] = 1
    gstreamer: GStreamerConfig
    camera: CameraConfig
    inference: InferenceConfig = InferenceConfig()
    grpc: GrpcConfig = GrpcConfig()
    runtime: RuntimeConfig = RuntimeConfig()


@dataclass(frozen=True, slots=True)
class LoadedServiceConfig:
    config: ServiceConfig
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


def _resolve_config_paths(document: dict[str, Any], base_directory: Path) -> None:
    inference = document.get("inference")
    if isinstance(inference, dict):
        for field in _ASSET_PATH_FIELDS:
            value = inference.get(field)
            if value is not None:
                inference[field] = _absolute_path(value, base_directory)

    grpc = document.get("grpc")
    tls = grpc.get("tls") if isinstance(grpc, dict) else None
    if isinstance(tls, dict):
        for field in ("certificate", "private_key"):
            value = tls.get(field)
            if value is not None:
                tls[field] = _absolute_path(value, base_directory)


def load_service_config(path: str | Path) -> LoadedServiceConfig:
    """Load strict YAML, expand ``${NAME}``, and resolve declared file paths."""

    config_path = Path(path).expanduser().resolve()
    raw = config_path.read_bytes()
    document = yaml.safe_load(raw)
    if not isinstance(document, dict):
        raise ValueError("Service configuration must be a YAML mapping")
    expanded = _expand_environment(document)
    assert isinstance(expanded, dict)
    _resolve_config_paths(expanded, config_path.parent)
    config = ServiceConfig.model_validate(expanded)
    return LoadedServiceConfig(
        config=config,
        path=config_path,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def validate_declared_files(config: ServiceConfig) -> None:
    """Validate model and TLS artifacts without allocating model/GPU state."""

    from teleop.runtime import resolve_runtime_paths

    runtime_paths = resolve_runtime_paths(config.inference.to_teleop_config())
    required = {
        "model checkpoint": runtime_paths.model_checkpoint,
        "MHR model": runtime_paths.mhr_model,
        "YOLO model": runtime_paths.yolo_model,
    }
    if config.inference.output_representation == "smplx_body_22":
        required.update(
            {
                "MHR-to-SMPL converter": runtime_paths.smpl_converter_model,
                "MHR-to-SMPL mapping": runtime_paths.smpl_mapping,
                "SMPL vertex sample indices": runtime_paths.smpl_sample_indices,
                "neutral SMPL-X model": runtime_paths.smplx_model,
            }
        )
    if (
        config.inference.temporal_batch_size > 1
        or config.inference.backbone_engine is not None
    ):
        label = (
            "batched backbone TensorRT engine"
            if config.inference.temporal_batch_size > 1
            else "backbone TensorRT engine"
        )
        required[label] = runtime_paths.backbone_engine
    missing = [
        f"{label}: {path}" for label, path in required.items() if not path.is_file()
    ]
    if config.grpc.tls is not None:
        for label, path in (
            ("TLS certificate", config.grpc.tls.certificate),
            ("TLS private key", config.grpc.tls.private_key),
        ):
            if not path.is_file():
                missing.append(f"{label}: {path}")
    if missing:
        raise FileNotFoundError("Missing required file(s):\n  " + "\n  ".join(missing))
