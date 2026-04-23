from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]


@dataclass
class TrackedObject:
    track_id: int
    label: str
    score: float
    box: tuple[int, int, int, int]
    center: tuple[int, int]
    age: int
    hits: int
    missed: int
    velocity: float = 0.0
    stable: bool = False
    classified_label: str | None = None
    classified_score: float | None = None
    last_classified_frame: int = -1


@dataclass
class ParkingSpot:
    spot_id: str
    name: str
    polygon: np.ndarray


@dataclass
class ParkingStatus:
    spot_id: str
    name: str
    occupied: bool
    occupant_track_id: int | None
    occupant_label: str | None
    occupant_model: str | None
    overlap_ratio: float


@dataclass
class FrameAnomaly:
    score: float
    reasons: list[str] = field(default_factory=list)
    unusual_motion_ratio: float = 0.0
    unknown_object_count: int = 0


@dataclass
class FrameResult:
    frame_index: int
    detections: list[Detection]
    tracks: list[TrackedObject]
    parking_statuses: list[ParkingStatus]
    anomaly: FrameAnomaly
