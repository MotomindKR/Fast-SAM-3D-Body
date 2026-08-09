"""GStreamer and gRPC deployment service for skeletal teleoperation."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import ServiceConfig
    from .rectification import CameraRectifier

__all__ = ["CameraRectifier", "ServiceConfig", "load_service_config"]


def __getattr__(name: str) -> Any:
    """Keep lightweight service helpers importable without the model runtime."""

    if name in ("ServiceConfig", "load_service_config"):
        from .config import ServiceConfig, load_service_config

        return {
            "ServiceConfig": ServiceConfig,
            "load_service_config": load_service_config,
        }[name]
    if name == "CameraRectifier":
        from .rectification import CameraRectifier

        return CameraRectifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
