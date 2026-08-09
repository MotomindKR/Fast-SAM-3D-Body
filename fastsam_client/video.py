from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from fastsam_service.gstreamer import (
    GStreamerEOS,
    GStreamerStreamError,
    load_gstreamer,
)
from fastsam_service.secrets import redact_secrets

from .config import ClientGStreamerConfig


@dataclass(frozen=True, slots=True)
class PreviewFrame:
    image_rgb: np.ndarray
    pts_ns: int
    discontinuity: bool


class CameraUdpPipeline:
    """Run one camera graph and copy only its bounded local preview output."""

    def __init__(self, config: ClientGStreamerConfig):
        modules = load_gstreamer()
        self.Gst = modules.Gst
        self.GstApp = modules.GstApp
        self.GstVideo = modules.GstVideo
        self.config = config
        self._stopped = False
        self._started = False

        try:
            self.pipeline = self.Gst.parse_launch(config.pipeline)
        except Exception as error:
            detail = redact_secrets(
                str(getattr(error, "message", "invalid pipeline syntax"))
            )
            raise GStreamerStreamError(
                f"Could not parse the client GStreamer pipeline: {detail}"
            ) from error

        find_by_name = getattr(self.pipeline, "get_by_name", None)
        if find_by_name is None:
            self.stop()
            raise GStreamerStreamError(
                "GStreamer description must form a pipeline with named sinks"
            )
        self.preview_sink = find_by_name(config.preview_appsink_name)
        self.udp_sink = find_by_name(config.udp_sink_name)
        self._validate_sinks()
        self._configure_low_latency_sinks()
        get_bus = getattr(self.pipeline, "get_bus", None)
        self.bus = None if get_bus is None else get_bus()
        if self.bus is None:
            self.stop()
            raise GStreamerStreamError("GStreamer pipeline did not provide a bus")

    def _validate_sinks(self) -> None:
        if self.preview_sink is None:
            self.stop()
            raise GStreamerStreamError(
                "GStreamer pipeline has no element named "
                f"{self.config.preview_appsink_name!r}"
            )
        if not isinstance(self.preview_sink, self.GstApp.AppSink):
            element_type = self.preview_sink.__gtype__.name
            self.stop()
            raise GStreamerStreamError(
                f"Element {self.config.preview_appsink_name!r} is "
                f"{element_type}, not an appsink"
            )
        if self.udp_sink is None:
            self.stop()
            raise GStreamerStreamError(
                "GStreamer pipeline has no element named "
                f"{self.config.udp_sink_name!r}"
            )
        factory = self.udp_sink.get_factory()
        factory_name = None if factory is None else factory.get_name()
        if factory_name != "udpsink":
            self.stop()
            raise GStreamerStreamError(
                f"Element {self.config.udp_sink_name!r} is "
                f"{factory_name or self.udp_sink.__gtype__.name}, not udpsink"
            )

    def _configure_low_latency_sinks(self) -> None:
        self.preview_sink.set_emit_signals(False)
        self.preview_sink.set_sync(False)
        self.preview_sink.set_max_buffers(1)
        self.preview_sink.set_last_sample_enabled(False)
        self.preview_sink.set_wait_on_eos(False)
        if hasattr(self.preview_sink, "set_leaky_type"):
            self.preview_sink.set_leaky_type(self.GstApp.AppLeakyType.DOWNSTREAM)
        else:
            self.preview_sink.set_drop(True)
        # Never let a network sink clock or state transition hold up preview.
        self.udp_sink.set_sync(False)
        self.udp_sink.set_async_enabled(False)

    def start(self) -> None:
        if self._stopped:
            raise RuntimeError("Camera UDP pipeline cannot be restarted")
        if self._started:
            raise RuntimeError("Camera UDP pipeline is already running")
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
            raise GStreamerEOS("Client camera input reached end-of-stream")
        error, debug = message.parse_error()
        source_name = message.src.get_name() if message.src is not None else "unknown"
        detail = f": {debug}" if debug else ""
        text = redact_secrets(
            f"GStreamer error from {source_name}: {error.message}{detail}"
        )
        raise GStreamerStreamError(text)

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
            raise GStreamerStreamError("Preview sample has missing or ambiguous caps")
        structure = caps.get_structure(0)
        if structure.get_name() != "video/x-raw":
            raise GStreamerStreamError(
                f"Preview must receive video/x-raw, got {structure.get_name()}"
            )
        format_name = structure.get_string("format")
        if format_name != "RGB":
            raise GStreamerStreamError(
                f"Preview must receive video/x-raw format RGB, got {format_name!r}"
            )
        try:
            info = self.GstVideo.VideoInfo.new_from_caps(caps)
        except Exception as error:
            raise GStreamerStreamError(
                "Could not interpret preview video caps"
            ) from error
        expected = (self.config.preview_width, self.config.preview_height)
        if (info.width, info.height) != expected:
            raise GStreamerStreamError(
                "Preview frame size does not match configuration: "
                f"got {info.width}x{info.height}, expected "
                f"{expected[0]}x{expected[1]}"
            )
        return info

    def pull(self) -> PreviewFrame | None:
        if not self._started or self._stopped:
            raise RuntimeError("Camera UDP pipeline is not running")
        timeout = self.config.pull_timeout_ms * self.Gst.MSECOND
        sample = self.preview_sink.try_pull_sample(timeout)
        if sample is None:
            message = self._pop_terminal_message()
            if message is not None:
                self._raise_message(message)
            return None

        info = self._video_info(sample)
        buffer = sample.get_buffer()
        if buffer is None:
            raise GStreamerStreamError("Preview sample has no buffer")
        pts = int(buffer.pts)
        if pts == int(self.Gst.CLOCK_TIME_NONE) or pts < 0:
            raise GStreamerStreamError("Preview buffer has no valid PTS")

        success, map_info = buffer.map(self.Gst.MapFlags.READ)
        if not success:
            raise GStreamerStreamError("Could not map preview buffer")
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
                    f"Mapped preview is {len(map_info.data)} bytes; need {required}"
                )
            view = np.ndarray(
                shape=(int(info.height), int(info.width), 3),
                dtype=np.uint8,
                buffer=map_info.data,
                offset=offset,
                strides=(stride, 3, 1),
            )
            image = np.array(view, copy=True, order="C")
        finally:
            buffer.unmap(map_info)
        image.setflags(write=False)
        return PreviewFrame(
            image_rgb=image,
            pts_ns=pts,
            discontinuity=bool(buffer.has_flags(self.Gst.BufferFlags.DISCONT)),
        )

    @property
    def dropped_buffers(self) -> int:
        stats = self.preview_sink.get_stats()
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

    def __enter__(self) -> "CameraUdpPipeline":
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
