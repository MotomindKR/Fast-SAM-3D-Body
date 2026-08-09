from __future__ import annotations

from importlib.metadata import version
import os
import signal
import sys
import threading
import time
from typing import Any, Callable

import numpy as np
import PySide6

# The client-only environment installs PySide6-Essentials, which contains all
# Qt/OpenGL modules used here but omits two metadata attributes from the full
# PySide6 metapackage. pyqtgraph uses those attributes for binding detection.
if not hasattr(PySide6, "__version__"):
    PySide6.__version__ = version("PySide6-Essentials")
if not hasattr(PySide6, "__version_info__"):
    PySide6.__version_info__ = tuple(
        int(part) for part in PySide6.__version__.split(".")
    )

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QCloseEvent,
    QImage,
    QKeySequence,
    QPainter,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QPushButton,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


def _select_pyopengl_platform() -> None:
    """Match PyOpenGL's context lookup to Qt's Linux display backend."""

    qt_platform = os.environ.get("QT_QPA_PLATFORM", "").split(":", 1)[0].lower()
    session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()
    use_glx = qt_platform == "xcb" or (
        not qt_platform
        and (
            session_type == "x11"
            or (os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))
        )
    )
    use_egl = qt_platform.startswith("wayland") or (
        not qt_platform and not use_glx and bool(os.environ.get("WAYLAND_DISPLAY"))
    )
    desired = "glx" if use_glx else "egl" if use_egl else None
    if desired is None:
        return
    if "OpenGL" in sys.modules:
        current = os.environ.get("PYOPENGL_PLATFORM", "").lower()
        if current and current != desired:
            raise RuntimeError(
                "PyOpenGL was imported before the GUI with platform "
                f"{current!r}, but Qt requires {desired!r}"
            )
        return
    # The repository shell defaults to EGL for headless model rendering. X11
    # QOpenGLWidget contexts use GLX instead, so the desktop client must select
    # the matching lookup implementation before importing pyqtgraph.opengl.
    os.environ["PYOPENGL_PLATFORM"] = desired


_select_pyopengl_platform()

import pyqtgraph.opengl as gl

from .config import DisplayConfig
from .protocol import SkeletonSnapshot, SkeletonStreamInfo
from .state import ClientSnapshot, ClientState


def _exec_application_with_sigint(
    application: Any,
    stop_requested: threading.Event,
) -> int:
    """Run Qt while mapping terminal Ctrl-C to the normal shutdown path."""

    previous_handler = signal.getsignal(signal.SIGINT)

    def request_shutdown(_signum: int, _frame: object) -> None:
        stop_requested.set()
        application.quit()

    signal.signal(signal.SIGINT, request_shutdown)
    try:
        return int(application.exec())
    finally:
        signal.signal(signal.SIGINT, previous_handler)


class VideoWidget(QWidget):
    """Aspect-preserving, copy-free display of the retained RGB matrix."""

    def __init__(self, *, mirror: bool, parent: QWidget | None = None):
        super().__init__(parent)
        self._mirror = mirror
        self._array: np.ndarray | None = None
        self._image: QImage | None = None
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_rgb(self, image_rgb: np.ndarray) -> None:
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3:
            raise ValueError("VideoWidget expects an HxWx3 uint8 RGB matrix")
        if image_rgb.shape[2] != 3 or not image_rgb.flags.c_contiguous:
            raise ValueError("VideoWidget expects contiguous three-channel RGB")
        self._array = image_rgb
        height, width, _channels = image_rgb.shape
        image = QImage(
            image_rgb.data,
            width,
            height,
            int(image_rgb.strides[0]),
            QImage.Format.Format_RGB888,
        )
        # Mirroring is optional and intentionally happens only once per new
        # camera frame, not on every GUI refresh tick.
        self._image = image.mirrored(True, False) if self._mirror else image
        self.update()

    def paintEvent(self, _event: object) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(12, 14, 18))
        image = self._image
        if image is None or image.isNull():
            painter.setPen(QColor(155, 160, 170))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Waiting for camera frames…",
            )
            return
        source_size = image.size()
        target_size = source_size.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio
        )
        x = (self.width() - target_size.width()) / 2.0
        y = (self.height() - target_size.height()) / 2.0
        target = QRectF(x, y, target_size.width(), target_size.height())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(target, image)


def camera_to_viewer_coordinates(
    positions: np.ndarray,
    *,
    root_index: int,
    root_centered: bool,
) -> np.ndarray:
    """Map OpenCV camera axes (right, down, forward) to right, forward, up."""

    values = positions
    if root_centered:
        values = values - values[root_index]
    converted = np.column_stack((values[:, 0], values[:, 2], -values[:, 1]))
    return np.ascontiguousarray(converted, dtype=np.float32)


def confidence_colors(confidence: np.ndarray, *, stale: bool) -> np.ndarray:
    clipped = np.clip(confidence, 0.0, 1.0).astype(np.float32, copy=False)
    colors = np.empty((len(clipped), 4), dtype=np.float32)
    colors[:, 0] = 0.95 - 0.65 * clipped
    colors[:, 1] = 0.30 + 0.65 * clipped
    colors[:, 2] = 0.25 + 0.55 * clipped
    colors[:, 3] = 0.35 if stale else 0.95
    return colors


class SkeletonView(gl.GLViewWidget):
    def __init__(self, config: DisplayConfig, parent: QWidget | None = None):
        super().__init__(parent=parent)
        self.config = config
        self.setMinimumSize(400, 360)
        self.setBackgroundColor((12, 14, 18))

        self.grid = gl.GLGridItem()
        self.grid.setSize(config.axis_span_m, config.axis_span_m)
        spacing = max(0.05, config.axis_span_m / 10.0)
        self.grid.setSpacing(spacing, spacing)
        if config.show_grid:
            self.addItem(self.grid)

        self.axes = gl.GLAxisItem()
        axis_half = config.axis_span_m / 2.0
        self.axes.setSize(axis_half, axis_half, axis_half)
        self.addItem(self.axes)

        empty_positions = np.empty((0, 3), dtype=np.float32)
        empty_colors = np.empty((0, 4), dtype=np.float32)
        self.bones = gl.GLLinePlotItem(
            pos=empty_positions,
            color=empty_colors,
            width=3.0,
            antialias=True,
            mode="lines",
        )
        self.joints = gl.GLScatterPlotItem(
            pos=empty_positions,
            color=empty_colors,
            size=9.0,
            pxMode=True,
        )
        self.addItem(self.bones)
        self.addItem(self.joints)
        self.reset_camera()

    def reset_camera(self) -> None:
        self.setCameraPosition(
            distance=self.config.axis_span_m * 1.35,
            elevation=12.0,
            azimuth=-70.0,
        )

    def clear_skeleton(self) -> None:
        empty_positions = np.empty((0, 3), dtype=np.float32)
        empty_colors = np.empty((0, 4), dtype=np.float32)
        self.joints.setData(pos=empty_positions, color=empty_colors, size=9.0)
        self.bones.setData(pos=empty_positions, color=empty_colors, width=3.0)

    def set_skeleton(
        self,
        info: SkeletonStreamInfo,
        skeleton: SkeletonSnapshot,
        *,
        stale: bool,
    ) -> None:
        positions = camera_to_viewer_coordinates(
            skeleton.joint_positions,
            root_index=info.root_index,
            root_centered=self.config.root_centered,
        )
        confidence = skeleton.joint_confidence
        visible = confidence >= self.config.confidence_threshold
        joint_positions = positions[visible]
        joint_colors = confidence_colors(confidence[visible], stale=stale)
        self.joints.setData(
            pos=joint_positions,
            color=joint_colors,
            size=9.0,
            pxMode=True,
        )

        line_positions: list[np.ndarray] = []
        line_confidence: list[float] = []
        for child, parent in enumerate(info.joint_parents.tolist()):
            if parent < 0 or not (visible[child] and visible[parent]):
                continue
            line_positions.extend((positions[parent], positions[child]))
            edge_confidence = float(min(confidence[parent], confidence[child]))
            line_confidence.extend((edge_confidence, edge_confidence))
        if line_positions:
            bone_positions = np.ascontiguousarray(
                np.asarray(line_positions), dtype=np.float32
            )
            bone_colors = confidence_colors(
                np.asarray(line_confidence, dtype=np.float32), stale=stale
            )
        else:
            bone_positions = np.empty((0, 3), dtype=np.float32)
            bone_colors = np.empty((0, 4), dtype=np.float32)
        self.bones.setData(
            pos=bone_positions,
            color=bone_colors,
            width=3.0,
            mode="lines",
        )


def _label(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(
        "QLabel { color: #d9dde7; background: #191c22; "
        "padding: 7px 10px; border-radius: 3px; }"
    )
    return label


class TeleopWindow(QMainWindow):
    def __init__(
        self,
        *,
        config: DisplayConfig,
        state: ClientState,
        stop_requested: threading.Event,
        request_target_reset: Callable[[], None],
    ):
        super().__init__()
        self.config = config
        self.state = state
        self.stop_requested = stop_requested
        self.request_target_reset = request_target_reset
        self._last_preview_frame_count = 0
        self._last_skeleton_key: tuple[str, int] | None = None
        self._last_skeleton_stale: bool | None = None
        self._skeleton_visible = False
        self._last_status_update_ns = 0
        self._closing = False

        self.setWindowTitle(config.title)
        self.resize(1400, 760)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        video_pane = QWidget()
        video_layout = QVBoxLayout(video_pane)
        video_layout.setContentsMargins(8, 8, 4, 8)
        self.video_status = _label("Camera · waiting for frames")
        self.video = VideoWidget(mirror=config.mirror_preview)
        video_layout.addWidget(self.video_status)
        video_layout.addWidget(self.video, 1)

        skeleton_pane = QWidget()
        skeleton_layout = QVBoxLayout(skeleton_pane)
        skeleton_layout.setContentsMargins(4, 8, 8, 8)
        self.skeleton_status = _label("Skeleton · waiting for gRPC service")
        self.skeleton = SkeletonView(config)
        self.controls = _label(
            "Left-drag: rotate   Middle-drag: pan   Wheel: zoom   "
            "R: reset view   T: reset lost target"
        )
        self.reset_target_button = QPushButton("Reset lost target (T)")
        self.reset_target_button.setEnabled(False)
        self.reset_target_button.clicked.connect(self.request_target_reset)
        skeleton_layout.addWidget(self.skeleton_status)
        skeleton_layout.addWidget(self.skeleton, 1)
        skeleton_layout.addWidget(self.reset_target_button)
        skeleton_layout.addWidget(self.controls)

        splitter.addWidget(video_pane)
        splitter.addWidget(skeleton_pane)
        splitter.setSizes([700, 700])
        self.setCentralWidget(splitter)

        self._shortcuts = [
            QShortcut(QKeySequence("R"), self, activated=self.skeleton.reset_camera),
            QShortcut(
                QKeySequence("T"), self, activated=self.reset_target_button.click
            ),
            QShortcut(QKeySequence("Q"), self, activated=self.close),
            QShortcut(QKeySequence("Escape"), self, activated=self.close),
        ]
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(max(1, round(1000.0 / config.refresh_hz)))

    def _refresh(self) -> None:
        snapshot = self.state.snapshot()
        now_ns = time.monotonic_ns()
        update_status = now_ns - self._last_status_update_ns >= 250_000_000
        self._update_video(snapshot, update_status=update_status)
        self._update_skeleton(snapshot, now_ns=now_ns, update_status=update_status)
        if update_status:
            self._last_status_update_ns = now_ns
        if snapshot.terminal_failure is not None or self.stop_requested.is_set():
            self.close()

    def _update_video(self, snapshot: ClientSnapshot, *, update_status: bool) -> None:
        preview = snapshot.preview
        if (
            preview is not None
            and snapshot.preview_frames != self._last_preview_frame_count
        ):
            self.video.set_rgb(preview.image_rgb)
            self._last_preview_frame_count = snapshot.preview_frames
        if not update_status:
            return
        self.video_status.setText(
            f"Camera · {snapshot.preview_fps:.1f} fps · "
            f"{snapshot.preview_frames} frames · {snapshot.preview_drops} preview drops · "
            "RTP/H.264 over UDP"
        )

    def _update_skeleton(
        self,
        snapshot: ClientSnapshot,
        *,
        now_ns: int,
        update_status: bool,
    ) -> None:
        info = snapshot.stream_info
        skeleton = snapshot.skeleton
        tracking = snapshot.tracking
        reset_requesting = snapshot.target_reset_state == "requesting"
        can_reset = (
            snapshot.grpc_state == "connected"
            and tracking is not None
            and tracking.state == "LOST"
            and not reset_requesting
        )
        self.reset_target_button.setEnabled(can_reset)
        self.reset_target_button.setText(
            "Resetting target…" if reset_requesting else "Reset lost target (T)"
        )
        if info is None or skeleton is None:
            if self._skeleton_visible:
                self.skeleton.clear_skeleton()
                self._skeleton_visible = False
                self._last_skeleton_key = None
                self._last_skeleton_stale = None
            if not update_status:
                return
            if tracking is not None:
                track = "none" if tracking.track_id is None else str(tracking.track_id)
                reason = tracking.reason.replace("_", " ")
                reset_detail = ""
                if snapshot.target_reset_state in ("requesting", "failed"):
                    reset_detail = f" · {snapshot.target_reset_detail}"
                self.skeleton_status.setText(
                    f"Skeleton · {snapshot.grpc_state} · {tracking.state} · "
                    f"track {track} · {reason} · "
                    f"{tracking.candidate_count} candidate(s){reset_detail}"
                )
                return
            detail = f" · {snapshot.grpc_detail}" if snapshot.grpc_detail else ""
            self.skeleton_status.setText(f"Skeleton · {snapshot.grpc_state}{detail}")
            return
        key = (skeleton.stream_instance_id, skeleton.frame_id)
        age_ms = (now_ns - skeleton.received_monotonic_ns) / 1e6
        stale = age_ms > 1000.0 or snapshot.grpc_state != "connected"
        if key != self._last_skeleton_key or stale != self._last_skeleton_stale:
            self.skeleton.set_skeleton(info, skeleton, stale=stale)
            self._last_skeleton_key = key
            self._last_skeleton_stale = stale
            self._skeleton_visible = True
        if not update_status:
            return
        active_state = skeleton.tracking_state if tracking is None else tracking.state
        track_id = skeleton.track_id if tracking is None else tracking.track_id
        track = "none" if track_id is None else str(track_id)
        stale_text = " · STALE" if stale else ""
        self.skeleton_status.setText(
            f"Skeleton · {snapshot.grpc_state}{stale_text} · "
            f"{snapshot.skeleton_fps:.1f} fps · frame {skeleton.frame_id} · "
            f"track {track} · {active_state} · "
            f"model {skeleton.pipeline_latency_ms:.1f} ms · age {age_ms:.0f} ms"
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self._closing:
            self._closing = True
            self.stop_requested.set()
            self.timer.stop()
        event.accept()


def run_gui(
    *,
    config: DisplayConfig,
    state: ClientState,
    stop_requested: threading.Event,
    request_target_reset: Callable[[], None],
) -> int:
    application = QApplication.instance()
    owns_application = application is None
    if application is None:
        application = QApplication([])
    application.setApplicationName("Fast SAM 3D Body Client")
    window = TeleopWindow(
        config=config,
        state=state,
        stop_requested=stop_requested,
        request_target_reset=request_target_reset,
    )
    window.show()
    if not owns_application:
        return 0
    return _exec_application_with_sigint(application, stop_requested)
