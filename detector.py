from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vision_monitor.models import Detection


@dataclass
class DetectorConfig:
    model_name: str = "yolo11s.pt"
    threshold: float = 0.45
    min_box_area: int = 900
    device: str = "cpu"


class YOLODetector:
    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for YOLO detection. Install it with `pip install ultralytics`."
            ) from exc

        self.model = YOLO(config.model_name)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=frame_bgr,
            conf=self.config.threshold,
            device=self.config.device,
            verbose=False,
        )
        if not results:
            return []

        detections: list[Detection] = []
        result = results[0]
        boxes = result.boxes
        if boxes is None:
            return detections

        class_names = result.names
        for xyxy, conf, cls_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            x1, y1, x2, y2 = [int(round(value)) for value in xyxy]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_bgr.shape[1] - 1, x2)
            y2 = min(frame_bgr.shape[0] - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            if (x2 - x1) * (y2 - y1) < self.config.min_box_area:
                continue
            detections.append(
                Detection(
                    label=str(class_names[int(cls_id)]),
                    score=float(conf),
                    box=(x1, y1, x2, y2),
                )
            )
        return detections
