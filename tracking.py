from __future__ import annotations

import math
from dataclasses import dataclass

from vision_monitor.models import Detection, TrackedObject


def _box_center(box: tuple[int, int, int, int]) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def _distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class TrackerConfig:
    max_distance: float = 90.0
    max_missed: int = 12
    min_hits: int = 3


class CentroidTracker:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._next_id = 1
        self._tracks: dict[int, TrackedObject] = {}

    def update(self, detections: list[Detection]) -> list[TrackedObject]:
        # Greedy centroid matching is enough for an MVP with a fixed camera and short occlusions.
        unmatched_track_ids = set(self._tracks.keys())
        unmatched_detection_ids = set(range(len(detections)))
        matches: list[tuple[int, int]] = []

        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for det_index, detection in enumerate(detections):
                if detection.label != track.label:
                    continue
                distance = _distance(track.center, _box_center(detection.box))
                candidates.append((distance, track_id, det_index))

        for distance, track_id, det_index in sorted(candidates, key=lambda item: item[0]):
            if distance > self.config.max_distance:
                continue
            if track_id not in unmatched_track_ids or det_index not in unmatched_detection_ids:
                continue
            matches.append((track_id, det_index))
            unmatched_track_ids.remove(track_id)
            unmatched_detection_ids.remove(det_index)

        for track_id, det_index in matches:
            detection = detections[det_index]
            track = self._tracks[track_id]
            new_center = _box_center(detection.box)
            track.velocity = _distance(track.center, new_center)
            track.box = detection.box
            track.center = new_center
            track.score = detection.score
            track.age += 1
            track.hits += 1
            track.missed = 0
            track.stable = track.hits >= self.config.min_hits

        for track_id in list(unmatched_track_ids):
            track = self._tracks[track_id]
            track.age += 1
            track.missed += 1
            track.stable = track.hits >= self.config.min_hits
            if track.missed > self.config.max_missed:
                del self._tracks[track_id]

        for det_index in unmatched_detection_ids:
            detection = detections[det_index]
            center = _box_center(detection.box)
            self._tracks[self._next_id] = TrackedObject(
                track_id=self._next_id,
                label=detection.label,
                score=detection.score,
                box=detection.box,
                center=center,
                age=1,
                hits=1,
                missed=0,
                velocity=0.0,
                stable=False,
            )
            self._next_id += 1

        return sorted(self._tracks.values(), key=lambda track: track.track_id)
