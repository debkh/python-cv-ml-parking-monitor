from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from vision_monitor.models import ParkingSpot, ParkingStatus, TrackedObject

VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle"}


def load_parking_spots(path: str | Path) -> list[ParkingSpot]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    spots: list[ParkingSpot] = []
    for item in data["spots"]:
        polygon = np.asarray(item["polygon"], dtype=np.int32)
        spots.append(ParkingSpot(spot_id=item["id"], name=item["name"], polygon=polygon))
    return spots


def save_parking_spots(path: str | Path, spots: list[ParkingSpot]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "spots": [
            {
                "id": spot.spot_id,
                "name": spot.name,
                "polygon": spot.polygon.astype(int).tolist(),
            }
            for spot in spots
        ]
    }
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def bbox_polygon(box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)


def polygon_overlap_ratio(spot_polygon: np.ndarray, box: tuple[int, int, int, int]) -> float:
    rect_poly = bbox_polygon(box).astype(np.float32)
    spot_poly = spot_polygon.astype(np.float32)
    overlap_area, _ = cv2.intersectConvexConvex(spot_poly, rect_poly)
    if overlap_area <= 0:
        return 0.0
    box_area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    return float(overlap_area / box_area)


def infer_parking_statuses(
    spots: list[ParkingSpot],
    tracks: list[TrackedObject],
    occupancy_threshold: float = 0.20,
) -> list[ParkingStatus]:
    vehicle_tracks = [track for track in tracks if track.label in VEHICLE_LABELS and track.stable]
    statuses: list[ParkingStatus] = []
    for spot in spots:
        best_track: TrackedObject | None = None
        best_overlap = 0.0
        for track in vehicle_tracks:
            overlap = polygon_overlap_ratio(spot.polygon, track.box)
            if overlap > best_overlap:
                best_overlap = overlap
                best_track = track
        occupied = best_track is not None and best_overlap >= occupancy_threshold
        statuses.append(
            ParkingStatus(
                spot_id=spot.spot_id,
                name=spot.name,
                occupied=occupied,
                occupant_track_id=best_track.track_id if occupied else None,
                occupant_label=best_track.label if occupied else None,
                occupant_model=best_track.classified_label if occupied else None,
                overlap_ratio=best_overlap,
            )
        )
    return statuses
