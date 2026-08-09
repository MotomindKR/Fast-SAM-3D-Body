from __future__ import annotations

from dataclasses import dataclass
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from .secrets import redact_secrets

if TYPE_CHECKING:
    from .config import CameraConfig, GStreamerConfig


class GStreamerUnavailableError(RuntimeError):
    pass


class GStreamerStreamError(RuntimeError):
    pass


class GStreamerEOS(GStreamerStreamError):
    pass


_GST_MODULES: SimpleNamespace | None = None
_GST_LOCK = threading.Lock()


def load_gstreamer() -> SimpleNamespace:
    """Load GStreamer lazily so importing the Python package stays lightweight."""

    global _GST_MODULES
    with _GST_LOCK:
        if _GST_MODULES is not None:
            return _GST_MODULES
        try:
            import gi

            gi.require_version("Gst", "1.0")
            gi.require_version("GstApp", "1.0")
            gi.require_version("GstVideo", "1.0")
            from gi.repository import Gst, GstApp, GstVideo
        except (ImportError, ValueError) as error:
            raise GStreamerUnavailableError(
                "GStreamer Python introspection is unavailable. Enter the repository "
                "with `nix develop`, which supplies prebuilt PyGObject and GStreamer; "
                "the OpenCV wheel does not need to be rebuilt."
            ) from error
        Gst.init(None)
        _GST_MODULES = SimpleNamespace(Gst=Gst, GstApp=GstApp, GstVideo=GstVideo)
        return _GST_MODULES


@dataclass(slots=True)
class MappedRGBFrame:
    image_rgb: np.ndarray
    pts_ns: int
    discontinuity: bool
    _buffer: Any
    _map_info: Any
    _sample: Any
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._buffer.unmap(self._map_info)
        self.image_rgb = np.empty((0, 0, 3), dtype=np.uint8)
        self._sample = None

    def __enter__(self) -> "MappedRGBFrame":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class GStreamerSource:
    """Pull fixed-size RGB matrices from one bounded GStreamer appsink."""

    def __init__(self, config: GStreamerConfig, camera: CameraConfig):
        modules = load_gstreamer()
        self.Gst = modules.Gst
        self.GstApp = modules.GstApp
        self.GstVideo = modules.GstVideo
        self.config = config
        self.camera = camera
        self._stopped = False
        self._started = False

        try:
            self.pipeline = self.Gst.parse_launch(config.pipeline)
        except Exception as error:
            detail = redact_secrets(
                str(getattr(error, "message", "invalid pipeline syntax"))
            )
            raise GStreamerStreamError(
                f"Could not parse the configured GStreamer pipeline: {detail}"
            ) from error
        find_by_name = getattr(self.pipeline, "get_by_name", None)
        if find_by_name is None:
            self.stop()
            raise GStreamerStreamError(
                "GStreamer description must form a pipeline containing the named appsink"
            )
        self.appsink = find_by_name(config.appsink_name)
        if self.appsink is None:
            self.stop()
            raise GStreamerStreamError(
                f"GStreamer pipeline has no element named {config.appsink_name!r}"
            )
        if not isinstance(self.appsink, self.GstApp.AppSink):
            element_type = self.appsink.__gtype__.name
            self.stop()
            raise GStreamerStreamError(
                f"Element {config.appsink_name!r} is {element_type}, not an appsink"
            )
        self._configure_low_latency_sink()
        get_bus = getattr(self.pipeline, "get_bus", None)
        self.bus = None if get_bus is None else get_bus()
        if self.bus is None:
            self.stop()
            raise GStreamerStreamError("GStreamer pipeline did not provide a bus")

    def _configure_low_latency_sink(self) -> None:
        # Use the typed GstApp/GstBaseSink API. It works across PyGObject
        # versions that do not expose inherited properties via set_property().
        self.appsink.set_emit_signals(False)
        self.appsink.set_sync(False)
        self.appsink.set_max_buffers(1)
        self.appsink.set_last_sample_enabled(False)
        self.appsink.set_wait_on_eos(False)
        # GStreamer 1.28 replaces the boolean drop property with leaky-type.
        if hasattr(self.appsink, "set_leaky_type"):
            self.appsink.set_leaky_type(self.GstApp.AppLeakyType.DOWNSTREAM)
        else:
            self.appsink.set_drop(True)

    def start(self) -> None:
        if self._stopped:
            raise RuntimeError("GStreamer source cannot be restarted")
        if self._started:
            raise RuntimeError("GStreamer source is already running")
        result = self.pipeline.set_state(self.Gst.State.PLAYING)
        if result == self.Gst.StateChangeReturn.FAILURE:
            self._raise_bus_message_or("GStreamer pipeline failed to enter PLAYING")
        timeout = int(self.config.startup_timeout_s * self.Gst.SECOND)
        state_result, current, _pending = self.pipeline.get_state(timeout)
        if state_result == self.Gst.StateChangeReturn.FAILURE:
            self._raise_bus_message_or("GStreamer pipeline failed during startup")
        if state_result == self.Gst.StateChangeReturn.ASYNC and current not in (
            self.Gst.State.PAUSED,
            self.Gst.State.PLAYING,
        ):
            self.stop()
            raise GStreamerStreamError("GStreamer pipeline startup timed out")
        self._started = True

    def _pop_terminal_message(self) -> Any | None:
        return self.bus.timed_pop_filtered(
            0,
            self.Gst.MessageType.ERROR | self.Gst.MessageType.EOS,
        )

    def _raise_message(self, message: Any) -> None:
        if message.type == self.Gst.MessageType.EOS:
            raise GStreamerEOS("GStreamer input reached end-of-stream")
        error, debug = message.parse_error()
        source_name = message.src.get_name() if message.src is not None else "unknown"
        detail = f": {debug}" if debug else ""
        message_text = redact_secrets(
            f"GStreamer error from {source_name}: {error.message}{detail}"
        )
        raise GStreamerStreamError(message_text)

    def _raise_bus_message_or(self, fallback: str) -> None:
        message = self._pop_terminal_message()
        if message is not None:
            self.stop()
            self._raise_message(message)
        self.stop()
        raise GStreamerStreamError(fallback)

    def _video_info(self, sample: Any) -> Any:
        caps = sample.get_caps()
        if caps is None or caps.get_size() != 1:
            raise GStreamerStreamError("appsink sample has missing or ambiguous caps")
        structure = caps.get_structure(0)
        if structure.get_name() != "video/x-raw":
            raise GStreamerStreamError(
                f"appsink must receive video/x-raw, got {structure.get_name()}"
            )
        format_name = structure.get_string("format")
        if format_name != "RGB":
            raise GStreamerStreamError(
                f"appsink must receive video/x-raw format RGB, got {format_name!r}"
            )
        try:
            info = self.GstVideo.VideoInfo.new_from_caps(caps)
        except Exception as error:
            raise GStreamerStreamError(
                "Could not interpret appsink video caps"
            ) from error
        if (info.width, info.height) != (
            self.camera.input_width,
            self.camera.input_height,
        ):
            raise GStreamerStreamError(
                "GStreamer frame size does not match calibration: "
                f"got {info.width}x{info.height}, expected "
                f"{self.camera.input_width}x{self.camera.input_height}"
            )
        return info

    def pull(self) -> MappedRGBFrame | None:
        if not self._started or self._stopped:
            raise RuntimeError("GStreamer source is not running")
        timeout = self.config.pull_timeout_ms * self.Gst.MSECOND
        sample = self.appsink.try_pull_sample(timeout)
        if sample is None:
            message = self._pop_terminal_message()
            if message is not None:
                self._raise_message(message)
            return None

        info = self._video_info(sample)
        buffer = sample.get_buffer()
        if buffer is None:
            raise GStreamerStreamError("appsink sample has no buffer")
        pts = int(buffer.pts)
        if pts == int(self.Gst.CLOCK_TIME_NONE):
            raise GStreamerStreamError("GStreamer buffer has no PTS")
        if pts < 0:
            raise GStreamerStreamError("GStreamer buffer PTS must be non-negative")

        success, map_info = buffer.map(self.Gst.MapFlags.READ)
        if not success:
            raise GStreamerStreamError("Could not map GStreamer buffer")
        try:
            offset = int(info.offset[0])
            stride = int(info.stride[0])
            row_bytes = int(info.width) * 3
            if stride < row_bytes:
                raise GStreamerStreamError(
                    f"Invalid RGB row stride {stride}; expected at least {row_bytes}"
                )
            required = offset + stride * (int(info.height) - 1) + row_bytes
            if len(map_info.data) < required:
                raise GStreamerStreamError(
                    f"Mapped buffer is {len(map_info.data)} bytes; need {required}"
                )
            image = np.ndarray(
                shape=(int(info.height), int(info.width), 3),
                dtype=np.uint8,
                buffer=map_info.data,
                offset=offset,
                strides=(stride, 3, 1),
            )
        except BaseException:
            buffer.unmap(map_info)
            raise
        discontinuity = bool(buffer.has_flags(self.Gst.BufferFlags.DISCONT))
        return MappedRGBFrame(image, pts, discontinuity, buffer, map_info, sample)

    @property
    def dropped_buffers(self) -> int:
        stats = self.appsink.get_stats()
        if stats is None or not stats.has_field("dropped"):
            return 0
        try:
            return int(stats.get_value("dropped"))
        except (TypeError, ValueError):
            return 0

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        if hasattr(self, "pipeline"):
            self.pipeline.set_state(self.Gst.State.NULL)

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "GStreamerSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
