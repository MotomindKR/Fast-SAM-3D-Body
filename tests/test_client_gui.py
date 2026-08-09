from __future__ import annotations

import signal
import threading

import numpy as np
import pytest

from fastsam_client.gui import (
    _exec_application_with_sigint,
    camera_to_viewer_coordinates,
    confidence_colors,
)


class _SignalApplication:
    def __init__(self) -> None:
        self.quit_requested = False

    def exec(self) -> int:
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)
        return 0

    def quit(self) -> None:
        self.quit_requested = True


def test_sigint_requests_clean_application_shutdown() -> None:
    application = _SignalApplication()
    stop_requested = threading.Event()
    previous_handler = signal.getsignal(signal.SIGINT)

    result = _exec_application_with_sigint(application, stop_requested)

    assert result == 0
    assert application.quit_requested
    assert stop_requested.is_set()
    assert signal.getsignal(signal.SIGINT) is previous_handler


def test_camera_to_viewer_coordinates_is_root_centered_and_right_handed() -> None:
    positions = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=np.float32)
    converted = camera_to_viewer_coordinates(
        positions, root_index=0, root_centered=True
    )

    np.testing.assert_allclose(converted, [[0, 0, 0], [1, 3, -2]])
    assert converted.flags.c_contiguous


def test_confidence_colors_fade_stale_skeleton() -> None:
    confidence = np.array([0.0, 1.0], dtype=np.float32)
    live = confidence_colors(confidence, stale=False)
    stale = confidence_colors(confidence, stale=True)

    assert live.shape == (2, 4)
    assert live[1, 1] > live[0, 1]
    assert stale[:, 3].tolist() == pytest.approx([0.35, 0.35])
    assert live[:, 3].tolist() == pytest.approx([0.95, 0.95])
