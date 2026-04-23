from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from vision_monitor.models import ParkingStatus


class OccupancyEventRecorder:
    def __init__(
        self,
        event_log_path: str | Path,
        snapshot_dir: str | Path,
        confirm_frames: int = 5,
        min_event_gap_frames: int = 30,
    ) -> None:
        self.event_log_path = Path(event_log_path)
        self.event_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self.confirm_frames = max(confirm_frames, 1)
        self.min_event_gap_frames = max(min_event_gap_frames, 0)

        self._stable_states: dict[str, bool] = {}
        self._candidate_states: dict[str, bool] = {}
        self._candidate_counts: dict[str, int] = {}
        self._last_event_frame: dict[str, int] = {}

    def process_frame(
        self,
        frame_index: int,
        parking_statuses: list[ParkingStatus],
        annotated_frame: np.ndarray,
    ) -> None:
        for status in parking_statuses:
            observed_state = status.occupied
            stable_state = self._stable_states.get(status.spot_id)
            if stable_state is None:
                self._stable_states[status.spot_id] = observed_state
                self._candidate_states[status.spot_id] = observed_state
                self._candidate_counts[status.spot_id] = 0
                continue

            if observed_state == stable_state:
                self._candidate_states[status.spot_id] = observed_state
                self._candidate_counts[status.spot_id] = 0
                continue

            candidate_state = self._candidate_states.get(status.spot_id)
            if candidate_state == observed_state:
                self._candidate_counts[status.spot_id] = self._candidate_counts.get(status.spot_id, 0) + 1
            else:
                self._candidate_states[status.spot_id] = observed_state
                self._candidate_counts[status.spot_id] = 1

            if self._candidate_counts[status.spot_id] < self.confirm_frames:
                continue

            last_event_frame = self._last_event_frame.get(status.spot_id)
            if last_event_frame is not None and frame_index - last_event_frame < self.min_event_gap_frames:
                continue

            self._stable_states[status.spot_id] = observed_state
            self._candidate_counts[status.spot_id] = 0
            self._last_event_frame[status.spot_id] = frame_index

            event_suffix = "occupied" if observed_state else "deoccupied"
            event_name = "spot_occupied" if observed_state else "spot_deoccupied"
            snapshot_path = self._save_snapshot(status.spot_id, frame_index, event_suffix, annotated_frame)
            self._log_event(event_name, frame_index, status, snapshot_path)

    def close(self) -> None:
        return None

    def _save_snapshot(
        self,
        spot_id: str,
        frame_index: int,
        event_suffix: str,
        annotated_frame: np.ndarray,
    ) -> str | None:
        snapshot_path = self.snapshot_dir / f"{spot_id}_{event_suffix}_{frame_index:06d}.jpg"
        if not cv2.imwrite(str(snapshot_path), annotated_frame):
            return None
        return str(snapshot_path)

    def _log_event(
        self,
        event_name: str,
        frame_index: int,
        status: ParkingStatus,
        snapshot_path: str | None,
    ) -> None:
        payload = {
            "event": event_name,
            "frame_index": frame_index,
            "spot_id": status.spot_id,
            "spot_name": status.name,
            "occupant_track_id": status.occupant_track_id,
            "occupant_label": status.occupant_label,
            "occupant_model": status.occupant_model,
            "overlap_ratio": status.overlap_ratio,
            "snapshot_path": snapshot_path,
        }
        with self.event_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
