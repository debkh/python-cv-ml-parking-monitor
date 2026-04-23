from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO


@dataclass
class BMWClassifierConfig:
    model_path: str = "runs/bmw_classify/baseline_yolo11n_cls/weights/best.pt"
    device: str = "cpu"
    confidence_threshold: float = 0.60


class BMWClassifier:
    def __init__(self, config: BMWClassifierConfig) -> None:
        self.config = config
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"BMW classifier checkpoint not found: {model_path}")
        self.model = YOLO(str(model_path))
        self.names = self.model.names

    def predict(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str | None, float | None]:
        x1, y1, x2, y2 = box
        crop = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if crop.size == 0:
            return None, None

        result = self.model.predict(source=crop, device=self.config.device, verbose=False)[0]
        probs = result.probs
        if probs is None:
            return None, None

        top1_index = int(probs.top1)
        top1_conf = float(probs.top1conf)
        if top1_conf < self.config.confidence_threshold:
            return None, top1_conf

        if isinstance(self.names, dict):
            label = self.names.get(top1_index)
        else:
            label = self.names[top1_index]
        return str(label), top1_conf
