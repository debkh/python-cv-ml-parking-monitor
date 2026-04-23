from __future__ import annotations

from vision_monitor.models import Detection, FrameAnomaly

KNOWN_LABELS = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "person",
    "bird",
}


def compute_anomaly(detections: list[Detection]) -> FrameAnomaly:
    unknown_detections = [det for det in detections if det.label not in KNOWN_LABELS]
    reasons = ["unknown_object"] if unknown_detections else []
    score = min(1.0, 0.15 * len(unknown_detections))
    return FrameAnomaly(
        score=score,
        reasons=reasons,
        unusual_motion_ratio=0.0,
        unknown_object_count=len(unknown_detections),
    )
