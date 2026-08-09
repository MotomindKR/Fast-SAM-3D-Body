from __future__ import annotations

import logging

import cv2
import numpy as np

from .config import CameraConfig


class CameraRectifier:
    """Precomputed calibrated CPU rectification for one fixed RGB stream."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self.input_size = (config.input_width, config.input_height)
        self.output_size = (
            config.rectification.output_width,
            config.rectification.output_height,
        )
        self.raw_camera_matrix = np.asarray(
            config.intrinsics.matrix(), dtype=np.float64
        )
        self.distortion = np.asarray(config.distortion, dtype=np.float64)
        identity = np.eye(3, dtype=np.float64)

        if config.model == "pinhole":
            new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
                self.raw_camera_matrix,
                self.distortion,
                self.input_size,
                config.rectification.balance,
                self.output_size,
                centerPrincipalPoint=False,
            )
            map_x, map_y = cv2.initUndistortRectifyMap(
                self.raw_camera_matrix,
                self.distortion,
                identity,
                new_camera_matrix,
                self.output_size,
                cv2.CV_16SC2,
            )
        else:
            fisheye_distortion = self.distortion.reshape(4, 1)
            new_camera_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                self.raw_camera_matrix,
                fisheye_distortion,
                self.input_size,
                identity,
                balance=config.rectification.balance,
                new_size=self.output_size,
                fov_scale=1.0,
            )
            if not _usable_camera_matrix(new_camera_matrix, self.output_size):
                logging.warning(
                    "OpenCV produced an unusable fisheye rectification matrix "
                    "(fx=%.3f fy=%.3f cx=%.3f cy=%.3f); preserving the "
                    "scaled calibrated intrinsics",
                    new_camera_matrix[0, 0],
                    new_camera_matrix[1, 1],
                    new_camera_matrix[0, 2],
                    new_camera_matrix[1, 2],
                )
                scale_x = self.output_size[0] / self.input_size[0]
                scale_y = self.output_size[1] / self.input_size[1]
                new_camera_matrix = np.diag([scale_x, scale_y, 1.0]) @ (
                    self.raw_camera_matrix
                )
            map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
                self.raw_camera_matrix,
                fisheye_distortion,
                identity,
                new_camera_matrix,
                self.output_size,
                cv2.CV_16SC2,
            )

        self.camera_matrix = np.asarray(new_camera_matrix, dtype=np.float32)
        self.camera_intrinsics = self.camera_matrix[None, :, :]
        self._map_x = map_x
        self._map_y = map_y

    def rectify(self, image_rgb: np.ndarray) -> np.ndarray:
        expected = (self.config.input_height, self.config.input_width, 3)
        if not isinstance(image_rgb, np.ndarray):
            raise TypeError("image_rgb must be a NumPy array")
        if image_rgb.dtype != np.uint8:
            raise TypeError(f"image_rgb must have dtype uint8, got {image_rgb.dtype}")
        if image_rgb.shape != expected:
            raise ValueError(
                f"Expected raw RGB shape {expected}, got {image_rgb.shape}"
            )
        rectified = cv2.remap(
            image_rgb,
            self._map_x,
            self._map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return np.ascontiguousarray(rectified, dtype=np.uint8)


def _usable_camera_matrix(matrix: np.ndarray, output_size: tuple[int, int]) -> bool:
    """Reject OpenCV fisheye projections that place the image off-canvas."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (3, 3) or not np.isfinite(values).all():
        return False
    width, height = output_size
    return bool(
        values[0, 0] > 0.0
        and values[1, 1] > 0.0
        and 0.0 <= values[0, 2] < width
        and 0.0 <= values[1, 2] < height
    )
