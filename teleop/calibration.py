from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_camera_intrinsics(path: str | Path) -> np.ndarray:
    """Load a calibrated 3x3 camera matrix as a single-camera batch."""

    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "camera_matrix" in data:
        matrix = np.asarray(data["camera_matrix"], dtype=np.float32)
    else:
        matrix = np.asarray(
            [
                [data["fx"], 0.0, data["cx"]],
                [0.0, data["fy"], data["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    if matrix.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 camera matrix, got {matrix.shape}")
    return matrix[None]
