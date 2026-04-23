from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class UndistortConfig:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    alpha: float = 0.0


def load_undistort_config(path: str | Path) -> UndistortConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float32)
    dist_coeffs = np.asarray(data["dist_coeffs"], dtype=np.float32).reshape(-1)
    alpha = float(data.get("alpha", 0.0))

    if camera_matrix.shape != (3, 3):
        raise ValueError("camera_matrix must be a 3x3 matrix")
    if dist_coeffs.size < 4:
        raise ValueError("dist_coeffs must contain at least 4 coefficients")

    return UndistortConfig(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        alpha=alpha,
    )


class FrameUndistorter:
    def __init__(self, config: UndistortConfig) -> None:
        self.config = config
        self._map1: np.ndarray | None = None
        self._map2: np.ndarray | None = None
        self._size: tuple[int, int] | None = None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        size = (width, height)
        if self._size != size or self._map1 is None or self._map2 is None:
            new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
                self.config.camera_matrix,
                self.config.dist_coeffs,
                size,
                self.config.alpha,
                size,
            )
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                self.config.camera_matrix,
                self.config.dist_coeffs,
                None,
                new_camera_matrix,
                size,
                cv2.CV_16SC2,
            )
            self._size = size
        return cv2.remap(frame, self._map1, self._map2, interpolation=cv2.INTER_LINEAR)
